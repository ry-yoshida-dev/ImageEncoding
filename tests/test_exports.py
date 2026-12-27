import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from array_type import Float32Array
from inference_engine import Device, GraphExportSettings, RuntimeKind, TritonProtocol
from inference_engine.testing import InProcessTritonServer
from license_kit import License
from PIL import Image
from reid_reference import clip_reid_vision_transformer, osnet_ain
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import tiny_settings

from image_encoding import (
    EncoderBackend,
    EncoderExporter,
    EncoderSettings,
    FeatureExtraction,
    FeatureOutput,
    ImageEncoder,
)
from image_encoding.exports import ImageEncoderManifest
from image_encoding.exports.graph_role import GraphRole

SIZES: tuple[tuple[int, int], ...] = ((40, 30), (31, 64), (32, 32))


def _assert_same_features(expected: ImageEncoder, exported: ImageEncoder) -> None:
    images: list[Image.Image] = random_images(*SIZES)
    references: dict[FeatureOutput, Float32Array] = expected.encode_images(images).to_outputs()
    features: dict[FeatureOutput, Float32Array] = exported.encode_images(images).to_outputs()
    assert list(features) == list(references)
    for output, values in references.items():
        np.testing.assert_allclose(features[output], values, rtol=1e-4, atol=2e-5, err_msg=output.name)
    if expected.text_encoder is None:
        assert exported.text_encoder is None
        return
    assert exported.text_encoder is not None
    assert exported.text_encoder.joint_space == expected.text_encoder.joint_space
    texts: list[str] = ["a photo of a Cat", "dog", "a"]
    np.testing.assert_allclose(exported.text_encoder.encode(texts), expected.text_encoder.encode(texts), atol=2e-5)


@pytest.mark.parametrize("architecture", [a for a in TinyArchitecture if a.is_grid_shared])
def test_onnx_runtime_matches_pytorch(architecture: TinyArchitecture, tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(architecture, tmp_path / "checkpoint")
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(settings, weights=str(tmp_path / "export"), runtime=RuntimeKind.ONNX)
    _assert_same_features(settings.build(), exported.build())


@pytest.mark.parametrize("architecture", [TinyArchitecture.CLIP, TinyArchitecture.METACLIP_2, TinyArchitecture.SIGLIP])
def test_patch_mean_is_exported(architecture: TinyArchitecture, tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(
        architecture, tmp_path / "checkpoint", parameters={"embedding_pooling": "patch_mean"}
    )
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(settings, weights=str(tmp_path / "export"), runtime=RuntimeKind.ONNX)
    _assert_same_features(settings.build(), exported.build())
    with pytest.raises(ValueError, match="parameters"):
        replace(exported, parameters={}).build()


@pytest.mark.parametrize("backend", [EncoderBackend.OSNET_AIN, EncoderBackend.CLIP_REID])
def test_reid_models_are_exported(backend: EncoderBackend, tmp_path: Path) -> None:
    state: dict[str, torch.Tensor] = (
        osnet_ain().state_dict()
        if backend is EncoderBackend.OSNET_AIN
        else {f"image_encoder.{name}": values for name, values in clip_reid_vision_transformer().state_dict().items()}
    )
    torch.save(state, tmp_path / "checkpoint.pth")
    settings: EncoderSettings = EncoderSettings(
        backend=backend,
        weights=str(tmp_path / "checkpoint.pth"),
        features=FeatureExtraction(is_l2_normalized=True),
        device=Device.CPU,
    )
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(settings, weights=str(tmp_path / "export"), runtime=RuntimeKind.ONNX)
    _assert_same_features(settings.build(), exported.build())


def test_triton_matches_pytorch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.CLIP, tmp_path / "checkpoint")
    manifest: ImageEncoderManifest = EncoderExporter().export(
        settings,
        tmp_path / "export",
        GraphExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="tiny_clip"),
    )
    assert manifest.image_encoder == "tiny_clip_image_encoder"
    server: InProcessTritonServer = InProcessTritonServer(
        tmp_path / "export" / ImageEncoderManifest.TRITON_REPOSITORY_DIRECTORY, TritonProtocol.HTTP, "triton:8000"
    )
    monkeypatch.setitem(sys.modules, TritonProtocol.HTTP.client_module, server.client_module())
    served: EncoderSettings = replace(
        settings, weights=str(tmp_path / "export"), runtime=RuntimeKind.TRITON, triton_url="triton:8000"
    )
    _assert_same_features(settings.build(), served.build())
    assert set(server.requests) == {"tiny_clip_image_encoder", "tiny_clip_text_encoder"}


def test_refuses_exports_made_with_other_settings(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.VIT, tmp_path / "checkpoint")
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(settings, weights=str(tmp_path / "export"), runtime=RuntimeKind.ONNX)
    with pytest.raises(ValueError, match="features"):
        replace(exported, features=FeatureExtraction()).build()
    with pytest.raises(ValueError, match="backend"):
        replace(exported, backend=EncoderBackend.CLIP).build()
    with pytest.raises(ValueError, match="runtime"):
        replace(exported, runtime=RuntimeKind.TRITON).build()
    with pytest.raises(ValueError, match="PYTORCH|pytorch"):
        EncoderExporter().export(exported, tmp_path / "again")
    replace(exported, weights_license=License.MIT).build()


def test_refuses_to_export_naflex(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.SIGLIP_2_NAFLEX, tmp_path / "checkpoint")
    with pytest.raises(ValueError, match="patch grid"):
        EncoderExporter().export(settings, tmp_path / "export")


@pytest.mark.parametrize("architecture", [TinyArchitecture.CLIP, TinyArchitecture.SIGLIP])
def test_each_graph_holds_the_weights_of_its_own_side(architecture: TinyArchitecture, tmp_path: Path) -> None:
    EncoderExporter().export(tiny_settings(architecture, tmp_path / "checkpoint"), tmp_path / "export")
    for role, other_side in ((GraphRole.IMAGE_ENCODER, "text_model"), (GraphRole.TEXT_ENCODER, "vision_model")):
        graph: onnx.ModelProto = onnx.load(str(tmp_path / "export" / f"{role}.onnx"), load_external_data=False)
        names: list[str] = [initializer.name for initializer in graph.graph.initializer]
        assert names
        assert not [name for name in names if other_side in name]
