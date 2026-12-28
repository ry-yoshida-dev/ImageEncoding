import pickle
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import Float32Array
from assertions import assert_close
from inference_engine import Device, RuntimeSettings
from model_downloader import DownloadedModel, ModelDownloader, ModelWeights, WeightsSettings
from PIL import Image
from reid_reference import clip_reid_vision_transformer, osnet_ain
from sample_images import random_images

from image_encoding import (
    EncoderBackend,
    EncoderLoader,
    EncoderSettings,
    FeatureSettings,
    ImageEncoder,
    ImageFeatures,
)
from image_encoding.backends.cnn.osnet_ain.weights import OSNET_AIN_WEIGHTS
from image_encoding.backends.vit.clip_reid.model import ClipReidImageModel
from image_encoding.results import TensorLayout

CROP_SIZES: tuple[tuple[int, int], ...] = ((60, 150), (128, 256), (31, 47))


def _reference_pixels(images: list[Image.Image], mean: list[float], deviation: list[float]) -> torch.Tensor:
    """
    Preprocess as the authors do with torchvision on PIL images: ``Resize`` bilinear, ``ToTensor``, ``Normalize``.
    """
    pixels: Float32Array = np.stack(
        [np.asarray(image.resize((128, 256), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0 for image in images]
    )
    scaled: Float32Array = ((pixels - np.array(mean)) / np.array(deviation)).astype(np.float32)
    return torch.from_numpy(scaled).permute(0, 3, 1, 2)


def _settings(
    backend: EncoderBackend, state: dict[str, torch.Tensor], directory: Path, features: FeatureSettings
) -> EncoderSettings:
    path: Path = directory / "checkpoint.pth"
    # Saved as DataParallel training does.
    torch.save({"state_dict": {f"module.{name}": values for name, values in state.items()}}, path)
    return EncoderSettings(
        backend=backend,
        weights=WeightsSettings(name=str(path)),
        features=features,
        execution=RuntimeSettings(device=Device.CPU, batch_size=2),
    )


def test_osnet_ain_returns_what_the_authors_evaluate(tmp_path: Path) -> None:
    reference: torch.nn.Module = osnet_ain()
    images: list[Image.Image] = random_images(*CROP_SIZES)
    encoder: ImageEncoder = EncoderLoader.load(
        _settings(EncoderBackend.OSNET_AIN, reference.state_dict(), tmp_path, FeatureSettings())
    )
    pixels: torch.Tensor = encoder.image_processor(images=images, return_tensors="pt")["pixel_values"]
    features: ImageFeatures[Float32Array] = encoder.encode_images(images)
    with torch.inference_mode():
        assert_close(features.global_feature, reference(pixels), 1e-5)
        assert_close(features.last.global_feature, features.local_feature.mean(axis=(2, 3)), 1e-5)
        # Feature maps reach about 10, where float32 rounding differs by some 1e-5 between batch sizes and CPUs.
        assert_close(features.local_feature, reference(pixels, return_featuremaps=True), 1e-4)
    assert features.global_feature.shape == (3, 512)
    expected: torch.Tensor = _reference_pixels(images, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # torchvision resizes with its own fixed-point rounding, at most one level of 255 from Pillow.
    assert_close(pixels, expected, 1.01 / 255 / 0.224)


def test_osnet_ain_layers_are_its_stages(tmp_path: Path) -> None:
    reference: torch.nn.Module = osnet_ain()
    settings: EncoderSettings = _settings(
        EncoderBackend.OSNET_AIN, reference.state_dict(), tmp_path, FeatureSettings(layers=(0, 1, 2, 3, 4))
    )
    features: ImageFeatures[Float32Array] = EncoderLoader.load(settings).encode_images(random_images((128, 256)))
    shapes: list[tuple[int, ...]] = [layer.local_feature.shape[1:] for layer in features.layers.values()]
    assert shapes == [(64, 64, 32), (256, 64, 32), (384, 32, 16), (512, 16, 8), (512, 16, 8)]


def test_clip_reid_returns_what_the_authors_evaluate(tmp_path: Path) -> None:
    reference: torch.nn.Module = clip_reid_vision_transformer()
    state: dict[str, torch.Tensor] = {
        f"image_encoder.{name}": values for name, values in reference.state_dict().items()
    }
    state["classifier.weight"] = torch.zeros(5, 128)
    feature_settings: FeatureSettings = FeatureSettings(layers=(11,))
    encoder: ImageEncoder = EncoderLoader.load(_settings(EncoderBackend.CLIP_REID, state, tmp_path, feature_settings))
    images: list[Image.Image] = random_images(*CROP_SIZES)
    pixels: torch.Tensor = encoder.image_processor(images=images, return_tensors="pt")["pixel_values"]
    features: ImageFeatures[Float32Array] = encoder.encode_images(images)
    with torch.inference_mode():
        before_last, last, projected = reference(pixels)
        # The authors join both class tokens before the BN necks, in evaluation with NECK_FEAT "before".
        expected: torch.Tensor = torch.cat([last[:, 0], projected[:, 0]], dim=1)
        normalized: torch.Tensor = reference.get_submodule("ln_post")(before_last)
    assert_close(features.global_feature, expected, 1e-5)
    # The class token before the projection can still be read.
    assert_close(features.last.global_feature, last[:, 0], 1e-5)
    assert_close(features.local_feature_map, last[:, 1:].transpose(1, 2).reshape(3, 128, 16, 8), 1e-5)
    assert_close(features.layer(11).local_feature_map, normalized[:, 1:].transpose(1, 2).reshape(3, 128, 16, 8), 1e-5)
    assert_close(pixels, _reference_pixels(images, [0.5] * 3, [0.5] * 3), 1.01 / 255 / 0.5)


def test_clip_reid_keeps_only_requested_layers() -> None:
    state: dict[str, torch.Tensor] = {
        f"image_encoder.{name}": values for name, values in clip_reid_vision_transformer().state_dict().items()
    }
    layout: TensorLayout = EncoderBackend.CLIP_REID.checkpoint_loader.layout(FeatureSettings(layers=(3,)))
    model: ClipReidImageModel = ClipReidImageModel.from_state(state, layout)
    outputs: list[weakref.ref[torch.Tensor]] = []
    alive: list[int] = []

    def record(_: torch.nn.Module, __: object, output: torch.Tensor) -> None:
        alive[:] = [layer for layer, tokens in enumerate(outputs, start=1) if tokens() is not None]
        outputs.append(weakref.ref(output))

    for block in model.transformer["resblocks"].children():
        block.register_forward_hook(record)
    with torch.inference_mode():
        model.eval()(torch.zeros(1, 3, 256, 128))
    # The input of the last block is that of layer 11.
    assert alive == [3, 11]


def test_refuses_checkpoints_it_cannot_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="camera"):
        EncoderLoader.load(
            _settings(EncoderBackend.CLIP_REID, {"cv_embed": torch.zeros(2, 4)}, tmp_path, FeatureSettings())
        )
    with pytest.raises(RuntimeError):
        EncoderLoader.load(_settings(EncoderBackend.OSNET_AIN, {"weight": torch.zeros(1)}, tmp_path, FeatureSettings()))


def test_unpickles_tensors_only(tmp_path: Path) -> None:
    torch.save({"state_dict": Path("/")}, tmp_path / "checkpoint.pth")
    settings: EncoderSettings = EncoderSettings(
        backend=EncoderBackend.OSNET_AIN, weights=WeightsSettings(name=str(tmp_path / "checkpoint.pth"))
    )
    with pytest.raises(pickle.UnpicklingError):
        EncoderLoader.load(settings)


def test_reads_the_format_before_pytorch_1_6_of_pinned_weights_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path: Path = tmp_path / "checkpoint.pth"
    reference: torch.nn.Module = osnet_ain()
    state: dict[str, torch.Tensor] = dict(reference.state_dict())
    pinned: ModelWeights = OSNET_AIN_WEIGHTS.get("osnet-ain-x1.0-msmt17")

    def resolve(*_: object, **__: object) -> DownloadedModel:
        return DownloadedModel(
            path=path, companion_paths=(), directory=tmp_path, weights=pinned, license=pinned.license
        )

    torch.save(state, path, _use_new_zipfile_serialization=False)
    with pytest.raises(pickle.UnpicklingError):
        EncoderLoader.load(EncoderSettings(backend=EncoderBackend.OSNET_AIN, weights=WeightsSettings(name=str(path))))
    monkeypatch.setattr(ModelDownloader, "resolve", resolve)
    settings: EncoderSettings = EncoderSettings(
        backend=EncoderBackend.OSNET_AIN,
        weights=WeightsSettings(name=pinned.name),
        execution=RuntimeSettings(device=Device.CPU),
    )
    images: list[Image.Image] = random_images((60, 150))
    encoder: ImageEncoder = EncoderLoader.load(settings)
    pixels: torch.Tensor = encoder.image_processor(images=images, return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        assert_close(encoder.encode_images(images).global_feature, reference(pixels), 1e-5)
