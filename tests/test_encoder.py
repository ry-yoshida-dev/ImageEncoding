from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import Float32Array
from inference_engine import Device, RuntimeSettings, TorchModelRuntime
from PIL import Image
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import TOKEN_LIMIT, save_checkpoint, tiny_model, tiny_settings
from transformers import BaseImageProcessor, CLIPImageProcessor

from image_encoding import (
    EncoderLoader,
    EncoderSettings,
    FeatureSettings,
    ImageEncoder,
    ImageFeatures,
    TextEncoder,
    WeightsSettings,
)


@pytest.mark.parametrize(
    "architecture", [TinyArchitecture.RESNET, TinyArchitecture.CLIP, TinyArchitecture.SIGLIP_2_NAFLEX]
)
def test_batches_do_not_change_features(architecture: TinyArchitecture, tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(architecture, tmp_path))
    images: list[Image.Image] = random_images((40, 30), (31, 64), (32, 32), (90, 20), (50, 50))
    together: ImageFeatures[Float32Array] = encoder.encode_images(images)
    assert together.image_count == 5
    for row, image in enumerate(images):
        alone: dict[str, Float32Array] = encoder.encode(image).to_model_tensors()
        for output, values in together.to_model_tensors().items():
            np.testing.assert_allclose(values[row], alone[output][0], atol=1e-5)
    assert [features.image_count for features in encoder.iter_encode_images(iter(images))] == [2, 2, 1]


@pytest.mark.parametrize(("batch_size", "expected_sizes"), [(None, [2, 2, 1]), (1, [1] * 5), (4, [4, 1])])
def test_tensors_are_encoded_in_the_batches_asked_for(
    batch_size: int | None, expected_sizes: list[int], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    sizes: list[int] = []
    run_tensors: Callable[[TorchModelRuntime, Mapping[str, torch.Tensor]], dict[str, torch.Tensor]] = (
        TorchModelRuntime.run_tensors
    )

    def record(runtime: TorchModelRuntime, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        sizes.append(len(inputs["pixel_values"]))
        return run_tensors(runtime, inputs)

    monkeypatch.setattr(TorchModelRuntime, "run_tensors", record)
    assert encoder.encode_tensors(random_images(*[(8, 8)] * 5), batch_size=batch_size).image_count == 5
    assert sizes == expected_sizes


def test_a_batch_size_below_one_is_refused(tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    with pytest.raises(ValueError, match="batch_size must be positive. got 0"):
        encoder.encode_tensors(random_images((8, 8)), batch_size=0)


def test_tensors_and_images_give_the_same_features(tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    images: list[Image.Image] = random_images((40, 30), (3, 64), (1, 1))
    tensors: list[torch.Tensor] = [torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1) for image in images]
    expected: Float32Array = encoder.encode_images(images).global_feature
    for features in (encoder.encode_tensors(tensors), encoder.encode_tensors(images)):
        assert features.global_feature.dtype == torch.float32
        np.testing.assert_allclose(features.global_feature, expected, atol=1e-6)
    batch: torch.Tensor = torch.stack([tensors[0], tensors[0]])
    np.testing.assert_allclose(encoder.encode_tensors(batch).global_feature[1], expected[0], atol=1e-6)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a GPU")
def test_features_stay_on_the_device(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.VIT, tmp_path)
    crops: list[torch.Tensor] = [torch.randint(0, 256, (3, 60, 24), dtype=torch.uint8, device="mps") for _ in range(3)]
    on_device: EncoderSettings = EncoderSettings(
        backend=settings.backend,
        weights=settings.weights,
        features=settings.features,
        execution=RuntimeSettings(device=Device.MPS),
    )
    features: ImageFeatures[torch.Tensor] = EncoderLoader.load(on_device).encode_tensors(crops)
    assert features.global_feature.device.type == "mps"
    expected: ImageFeatures[torch.Tensor] = EncoderLoader.load(settings).encode_tensors([crop.cpu() for crop in crops])
    np.testing.assert_allclose(features.cpu().global_feature, expected.global_feature, atol=2e-2)


@pytest.mark.parametrize(
    "images",
    [
        [],
        [torch.zeros(3, 8, 8)],
        [torch.zeros(8, 8, 3, dtype=torch.uint8)],
        [Image.new("I;16", (8, 8))],
    ],
)
def test_refuses_unusable_images(images: list[torch.Tensor], tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    with pytest.raises(ValueError):
        encoder.encode_tensors(images)


def test_unit_length_features(tmp_path: Path) -> None:
    feature_settings: FeatureSettings = FeatureSettings(layers=(1,))
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.CLIP, tmp_path, feature_settings))
    features: ImageFeatures[Float32Array] = encoder.encode_images(random_images((40, 30)))
    assert encoder.text_encoder is not None
    for vectors in (
        features.l2_normalized_global_feature,
        features.last.l2_normalized_global_feature,
        features.layer(1).l2_normalized_global_feature,
        encoder.text_encoder.encode(["cat"], is_l2_normalized=True),
    ):
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("architecture", [TinyArchitecture.CLIP, TinyArchitecture.SIGLIP])
def test_texts_are_prepared_as_the_model_was_trained(architecture: TinyArchitecture, tmp_path: Path) -> None:
    text_encoder: TextEncoder | None = EncoderLoader.load(tiny_settings(architecture, tmp_path)).text_encoder
    assert text_encoder is not None
    assert text_encoder.token_limit == TOKEN_LIMIT
    is_case_ignored: bool = architecture is TinyArchitecture.SIGLIP
    embeddings: Float32Array = text_encoder.encode(["a photo of a CAT", "a photo of a cat"], batch_size=1)
    assert np.allclose(embeddings[0], embeddings[1], atol=1e-6) is is_case_ignored


def test_long_texts_are_cut_or_refused(tmp_path: Path) -> None:
    text_encoder: TextEncoder | None = EncoderLoader.load(tiny_settings(TinyArchitecture.CLIP, tmp_path)).text_encoder
    assert text_encoder is not None
    longest: str = " ".join(["cat"] * (TOKEN_LIMIT - 1))
    long_text: str = f"{longest} cat dog"
    np.testing.assert_allclose(text_encoder.encode([long_text]), text_encoder.encode([longest]), atol=1e-6)
    text_encoder.encode([longest], is_truncated=False)
    with pytest.raises(ValueError, match="16 tokens. got 18"):
        text_encoder.encode(["dog", long_text], is_truncated=False)
    with pytest.raises(ValueError):
        text_encoder.encode([])


def test_clip_without_a_processor_is_prepared_as_openai_clip(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.CLIP, tmp_path)
    (tmp_path / "preprocessor_config.json").unlink()
    processor: BaseImageProcessor = EncoderLoader.load(settings).image_processor
    assert isinstance(processor, CLIPImageProcessor)
    assert dict(processor.crop_size) == {"height": 32, "width": 32}


def test_pickled_weights_need_permission(tmp_path: Path) -> None:
    directory: Path = save_checkpoint(TinyArchitecture.VIT, tmp_path)
    (directory / "model.safetensors").unlink()
    torch.save(tiny_model(TinyArchitecture.VIT).state_dict(), directory / "pytorch_model.bin")
    settings: dict[bool, EncoderSettings] = {
        is_allowed: EncoderSettings(
            backend=TinyArchitecture.VIT.backend,
            weights=WeightsSettings(name=str(directory), is_pickle_allowed=is_allowed),
            execution=RuntimeSettings(device=Device.CPU),
        )
        for is_allowed in (False, True)
    }
    with pytest.raises(OSError, match="safetensors"):
        EncoderLoader.load(settings[False])
    assert EncoderLoader.load(settings[True]).encode(random_images((8, 8))[0]).image_count == 1


def test_refuses_a_checkpoint_of_another_architecture(tmp_path: Path) -> None:
    directory: Path = save_checkpoint(TinyArchitecture.VIT, tmp_path)
    settings: EncoderSettings = EncoderSettings(
        backend=TinyArchitecture.CLIP.backend, weights=WeightsSettings(name=str(directory))
    )
    with pytest.raises(ValueError, match="is a vit checkpoint.*this one loads"):
        EncoderLoader.load(settings)


@pytest.mark.parametrize("architecture", [a for a in TinyArchitecture if a.is_joint])
def test_the_last_layer_does_not_depend_on_requested_layers(architecture: TinyArchitecture, tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(architecture, tmp_path)
    images: list[Image.Image] = random_images((40, 30), (31, 64))
    last_only: ImageEncoder = EncoderLoader.load(replace(settings, features=replace(settings.features, layers=())))
    expected: ImageFeatures[Float32Array] = EncoderLoader.load(settings).encode_images(images)
    features: ImageFeatures[Float32Array] = last_only.encode_images(images)
    np.testing.assert_allclose(features.global_feature, expected.global_feature, atol=1e-6)
    np.testing.assert_allclose(features.last.global_feature, expected.last.global_feature, atol=1e-6)
    assert last_only.is_grid_shared is architecture.is_grid_shared
