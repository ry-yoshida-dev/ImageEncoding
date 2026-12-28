import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from array_type import Float32Array, Float64Array
from geometry.planar import Box2DFormat, Boxes2D
from inference_engine import (
    Device,
    OnnxCheckpointExporter,
    OnnxExportSettings,
    OnnxModelSource,
    RuntimeKind,
    RuntimeSettings,
    TritonProtocol,
)
from inference_engine.testing import InProcessTritonServer
from license_kit import License, LicenseExpression
from model_downloader import ModelCatalog, ModelDownloader, WeightsSettings
from PIL import Image
from reid_reference import clip_reid_vision_transformer, osnet_ain
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import tiny_model, tiny_settings
from transformers import CLIPImageProcessor

from image_encoding import (
    EncoderBackend,
    EncoderExporter,
    EncoderLoader,
    EncoderSettings,
    FeatureSettings,
    ImageEncoder,
)
from image_encoding.export import ExportedImageEncoder, ExportedTextEncoder
from image_encoding.export.onnx import EncoderOnnxSource

ONNX_RUNTIME: RuntimeSettings = RuntimeSettings(device=Device.CPU, batch_size=2, runtime=RuntimeKind.ONNX)
SIZES: tuple[tuple[int, int], ...] = ((40, 30), (31, 64), (32, 32))


def _assert_same_features(expected: ImageEncoder, exported: ImageEncoder) -> None:
    images: list[Image.Image] = random_images(*SIZES)
    references: dict[str, Float32Array] = expected.encode_images(images).to_model_tensors()
    features: dict[str, Float32Array] = exported.encode_images(images).to_model_tensors()
    assert list(features) == list(references)
    for output, values in references.items():
        np.testing.assert_allclose(features[output], values, rtol=1e-4, atol=2e-5, err_msg=output)
    if expected.text_encoder is None:
        assert exported.text_encoder is None
        return
    assert exported.text_encoder is not None
    assert exported.text_encoder.logit_scale == expected.text_encoder.logit_scale
    assert exported.text_encoder.logit_bias == expected.text_encoder.logit_bias
    texts: list[str] = ["a photo of a Cat", "dog", "a"]
    np.testing.assert_allclose(exported.text_encoder.encode(texts), expected.text_encoder.encode(texts), atol=2e-5)


@pytest.mark.parametrize("architecture", [a for a in TinyArchitecture if a.is_grid_shared])
def test_onnx_runtime_matches_pytorch(architecture: TinyArchitecture, tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(architecture, tmp_path / "checkpoint")
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(
        settings, weights=WeightsSettings(name=str(tmp_path / "export")), execution=ONNX_RUNTIME
    )
    _assert_same_features(EncoderLoader.load(settings), EncoderLoader.load(exported))


def test_exports_encode_boxes_whole_too(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.CLIP, tmp_path / "checkpoint")
    CLIPImageProcessor(size={"shortest_edge": 36}, crop_size={"height": 32, "width": 32}).save_pretrained(
        tmp_path / "checkpoint"
    )
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(
        settings, weights=WeightsSettings(name=str(tmp_path / "export")), execution=ONNX_RUNTIME
    )
    images: list[Image.Image] = random_images((40, 200))
    boxes: Boxes2D[Float64Array] = Boxes2D(
        np.asarray([[3.0, 0.0, 30.0, 200.0], [3.0, 60.0, 30.0, 140.0], [0.0, 0.0, 1.0, 200.0]]), Box2DFormat.XYXY
    )
    vectors: list[Float32Array] = [
        EncoderLoader.load(choice).encode_boxes(images, boxes, np.zeros(3, dtype=np.int64)).global_feature
        for choice in (settings, exported, replace(exported, is_box_shown_whole=False))
    ]
    np.testing.assert_allclose(vectors[1], vectors[0], atol=2e-5)
    assert np.abs(vectors[2][0] - vectors[0][0]).max() > 1e-4


@pytest.mark.parametrize("architecture", [TinyArchitecture.CLIP, TinyArchitecture.METACLIP_2, TinyArchitecture.SIGLIP])
def test_patch_mean_is_exported(architecture: TinyArchitecture, tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(
        architecture, tmp_path / "checkpoint", FeatureSettings(is_patch_mean_embedded=True)
    )
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(
        settings, weights=WeightsSettings(name=str(tmp_path / "export")), execution=ONNX_RUNTIME
    )
    _assert_same_features(EncoderLoader.load(settings), EncoderLoader.load(exported))
    with pytest.raises(ValueError, match="features"):
        EncoderLoader.load(replace(exported, features=FeatureSettings()))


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
        weights=WeightsSettings(name=str(tmp_path / "checkpoint.pth")),
        features=FeatureSettings(layers=(1,)),
        execution=RuntimeSettings(device=Device.CPU),
    )
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(
        settings, weights=WeightsSettings(name=str(tmp_path / "export")), execution=ONNX_RUNTIME
    )
    _assert_same_features(EncoderLoader.load(settings), EncoderLoader.load(exported))


def test_triton_matches_pytorch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.CLIP, tmp_path / "checkpoint")
    exported_models: ExportedImageEncoder = EncoderExporter().export(
        settings,
        tmp_path / "export",
        OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="tiny_clip"),
    )
    assert exported_models.image_encoder == "tiny_clip_image_encoder"
    server: InProcessTritonServer = InProcessTritonServer(
        tmp_path / "export" / ExportedImageEncoder.TRITON_REPOSITORY_DIRECTORY, TritonProtocol.HTTP, "triton:8000"
    )
    monkeypatch.setitem(sys.modules, TritonProtocol.HTTP.client_module, server.client_module())
    served: EncoderSettings = replace(
        settings,
        weights=WeightsSettings(name=str(tmp_path / "export")),
        execution=replace(ONNX_RUNTIME, runtime=RuntimeKind.TRITON, triton_url="triton:8000"),
    )
    _assert_same_features(EncoderLoader.load(settings), EncoderLoader.load(served))
    assert set(server.requests) == {"tiny_clip_image_encoder", "tiny_clip_text_encoder"}


def test_refuses_exports_made_with_other_settings(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.VIT, tmp_path / "checkpoint")
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(
        settings, weights=WeightsSettings(name=str(tmp_path / "export")), execution=ONNX_RUNTIME
    )
    with pytest.raises(ValueError, match="features"):
        EncoderLoader.load(replace(exported, features=FeatureSettings()))
    with pytest.raises(ValueError, match="backend"):
        EncoderLoader.load(replace(exported, backend=EncoderBackend.CLIP))
    with pytest.raises(ValueError, match="runtime"):
        EncoderLoader.load(replace(exported, execution=replace(ONNX_RUNTIME, runtime=RuntimeKind.TRITON)))
    with pytest.raises(ValueError, match="PYTORCH|pytorch"):
        EncoderExporter().export(exported, tmp_path / "again")
    EncoderLoader.load(replace(exported, weights=replace(exported.weights, license=License.MIT)))


def test_a_failed_export_leaves_no_record_of_the_models_it_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.CLIP, tmp_path / "checkpoint")
    EncoderExporter().export(settings, tmp_path / "export")
    export_model = OnnxCheckpointExporter.export_model

    def fail_at_the_text_encoder(exporter: OnnxCheckpointExporter, role: str, source: OnnxModelSource) -> str:
        if role == ExportedTextEncoder.MODEL_NAME:
            raise RuntimeError("the conversion failed.")
        return export_model(exporter, role, source)

    monkeypatch.setattr(OnnxCheckpointExporter, "export_model", fail_at_the_text_encoder)
    with pytest.raises(RuntimeError, match="conversion failed"):
        EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(
        settings, weights=WeightsSettings(name=str(tmp_path / "export")), execution=ONNX_RUNTIME
    )
    with pytest.raises(FileNotFoundError):
        EncoderLoader.load(exported)


def test_an_export_that_fails_before_replacing_a_model_keeps_the_earlier_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.CLIP, tmp_path / "checkpoint")
    EncoderExporter().export(settings, tmp_path / "export")

    def fail(_: EncoderOnnxSource) -> dict[str, OnnxModelSource]:
        raise ValueError("the checkpoint cannot be traced.")

    monkeypatch.setattr(EncoderOnnxSource, "models", fail)
    with pytest.raises(ValueError, match="cannot be traced"):
        EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(
        settings, weights=WeightsSettings(name=str(tmp_path / "export")), execution=ONNX_RUNTIME
    )
    _assert_same_features(EncoderLoader.load(settings), EncoderLoader.load(exported))


def test_a_failed_export_of_an_image_encoder_leaves_no_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.VIT, tmp_path / "checkpoint")
    EncoderExporter().export(settings, tmp_path / "export")

    def fail(*_: object) -> None:
        raise OSError("the disk is full.")

    monkeypatch.setattr(EncoderOnnxSource, "save_companions", fail)
    with pytest.raises(OSError, match="disk is full"):
        EncoderExporter().export(settings, tmp_path / "export")
    with pytest.raises(FileNotFoundError):
        ExportedImageEncoder.read(tmp_path / "export")


def test_an_export_has_the_license_of_the_weights_it_was_made_from(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.RESNET, tmp_path / "checkpoint")
    record: ExportedImageEncoder = EncoderExporter().export(settings, tmp_path / "export")
    replace(record, source_weights="resnet-50").write(tmp_path / "export")
    exported: EncoderSettings = replace(
        settings, weights=WeightsSettings(name=str(tmp_path / "export")), execution=ONNX_RUNTIME
    )
    catalog: ModelCatalog = settings.backend.checkpoint_loader.WEIGHTS
    expected: LicenseExpression = ModelDownloader().check_use(catalog, WeightsSettings(name="resnet-50"))
    assert expected != EncoderLoader.load(settings).license
    assert EncoderLoader.load(exported).license == expected


def test_half_precision_weights_are_exported_in_float32(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.VIT, tmp_path / "checkpoint")
    tiny_model(TinyArchitecture.VIT).half().save_pretrained(tmp_path / "checkpoint")
    EncoderExporter().export(settings, tmp_path / "export")
    exported: EncoderSettings = replace(
        settings, weights=WeightsSettings(name=str(tmp_path / "export")), execution=ONNX_RUNTIME
    )
    _assert_same_features(EncoderLoader.load(settings), EncoderLoader.load(exported))


def test_refuses_to_export_naflex(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.SIGLIP_2_NAFLEX, tmp_path / "checkpoint")
    with pytest.raises(ValueError, match="patch grid"):
        EncoderExporter().export(settings, tmp_path / "export")


@pytest.mark.parametrize("architecture", [TinyArchitecture.CLIP, TinyArchitecture.SIGLIP])
def test_each_model_holds_the_weights_of_its_own_side(architecture: TinyArchitecture, tmp_path: Path) -> None:
    EncoderExporter().export(tiny_settings(architecture, tmp_path / "checkpoint"), tmp_path / "export")
    for exported_models, other_side in ((ExportedImageEncoder, "text_model"), (ExportedTextEncoder, "vision_model")):
        model: onnx.ModelProto = onnx.load(
            str(tmp_path / "export" / f"{exported_models.MODEL_NAME}.onnx"), load_external_data=False
        )
        names: list[str] = [initializer.name for initializer in model.graph.initializer]
        assert names
        assert not [name for name in names if other_side in name]
