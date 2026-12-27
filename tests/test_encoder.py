from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import Float32Array
from inference_engine import Device
from PIL import Image
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import TOKEN_LIMIT, save_checkpoint, tiny_model, tiny_settings
from transformers import BaseImageProcessor, CLIPImageProcessor

from image_encoding import (
    EncoderSettings,
    FeatureExtraction,
    FeatureOutput,
    ImageEncoder,
    ImageFeatures,
    ScoreActivation,
    TextEncoder,
)


@pytest.mark.parametrize(
    "architecture", [TinyArchitecture.RESNET, TinyArchitecture.CLIP, TinyArchitecture.SIGLIP_2_NAFLEX]
)
def test_batches_do_not_change_features(architecture: TinyArchitecture, tmp_path: Path) -> None:
    encoder: ImageEncoder = tiny_settings(architecture, tmp_path).build()
    images: list[Image.Image] = random_images((40, 30), (31, 64), (32, 32), (90, 20), (50, 50))
    together: ImageFeatures[Float32Array] = encoder.encode_images(images)
    assert together.image_count == 5
    for row, image in enumerate(images):
        alone: dict[FeatureOutput, Float32Array] = encoder.encode(image).to_outputs()
        for output, values in together.to_outputs().items():
            np.testing.assert_allclose(values[row], alone[output][0], atol=1e-5)
    assert [features.image_count for features in encoder.iter_encode_images(iter(images))] == [2, 2, 1]


def test_tensors_and_images_give_the_same_features(tmp_path: Path) -> None:
    encoder: ImageEncoder = tiny_settings(TinyArchitecture.VIT, tmp_path).build()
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
        backend=settings.backend, weights=settings.weights, features=settings.features, device=Device.MPS
    )
    features: ImageFeatures[torch.Tensor] = on_device.build().encode_tensors(crops)
    assert features.global_feature.device.type == "mps"
    expected: ImageFeatures[torch.Tensor] = settings.build().encode_tensors([crop.cpu() for crop in crops])
    np.testing.assert_allclose(features.cpu().global_feature, expected.global_feature, atol=2e-2)
    on_cpu: ImageFeatures[torch.Tensor] = replace(on_device, is_resized_on_cpu=True).build().encode_tensors(crops)
    assert on_cpu.global_feature.device.type == "mps"
    np.testing.assert_allclose(on_cpu.cpu().global_feature, expected.global_feature, atol=1e-4)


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
    encoder: ImageEncoder = tiny_settings(TinyArchitecture.VIT, tmp_path).build()
    with pytest.raises(ValueError):
        encoder.encode_tensors(images)


def test_unit_length_features(tmp_path: Path) -> None:
    extraction: FeatureExtraction = FeatureExtraction(layers=(1,), is_l2_normalized=True)
    encoder: ImageEncoder = tiny_settings(TinyArchitecture.CLIP, tmp_path, extraction).build()
    features: ImageFeatures[Float32Array] = encoder.encode_images(random_images((40, 30)))
    assert features.embedding is not None and encoder.text_encoder is not None
    for vectors in (
        features.global_feature,
        features.embedding,
        features.layer(1).global_feature,
        encoder.text_encoder.encode(["cat"], is_l2_normalized=True),
    ):
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("architecture", [TinyArchitecture.CLIP, TinyArchitecture.SIGLIP])
def test_texts_are_prepared_as_the_model_was_trained(architecture: TinyArchitecture, tmp_path: Path) -> None:
    text_encoder: TextEncoder | None = tiny_settings(architecture, tmp_path).build().text_encoder
    assert text_encoder is not None
    assert text_encoder.token_limit == TOKEN_LIMIT
    is_case_ignored: bool = architecture is TinyArchitecture.SIGLIP
    embeddings: Float32Array = text_encoder.encode(["a photo of a CAT", "a photo of a cat"], batch_size=1)
    assert np.allclose(embeddings[0], embeddings[1], atol=1e-6) is is_case_ignored
    activation: ScoreActivation = ScoreActivation.SIGMOID if is_case_ignored else ScoreActivation.SOFTMAX
    assert text_encoder.joint_space.score_activation is activation


def test_long_texts_are_cut_or_refused(tmp_path: Path) -> None:
    text_encoder: TextEncoder | None = tiny_settings(TinyArchitecture.CLIP, tmp_path).build().text_encoder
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
    processor: BaseImageProcessor = settings.build().image_processor
    assert isinstance(processor, CLIPImageProcessor)
    assert dict(processor.crop_size) == {"height": 32, "width": 32}


def test_pickled_weights_need_permission(tmp_path: Path) -> None:
    directory: Path = save_checkpoint(TinyArchitecture.VIT, tmp_path)
    (directory / "model.safetensors").unlink()
    torch.save(tiny_model(TinyArchitecture.VIT).state_dict(), directory / "pytorch_model.bin")
    settings: dict[bool, EncoderSettings] = {
        is_allowed: EncoderSettings(
            backend=TinyArchitecture.VIT.backend,
            parameters={"is_pickle_allowed": is_allowed},
            weights=str(directory),
            device=Device.CPU,
        )
        for is_allowed in (False, True)
    }
    with pytest.raises(OSError, match="safetensors"):
        settings[False].build()
    assert settings[True].build().encode(random_images((8, 8))[0]).image_count == 1


def test_refuses_a_checkpoint_of_another_architecture(tmp_path: Path) -> None:
    directory: Path = save_checkpoint(TinyArchitecture.VIT, tmp_path)
    settings: EncoderSettings = EncoderSettings(backend=TinyArchitecture.CLIP.backend, weights=str(directory))
    with pytest.raises(ValueError, match="is a vit checkpoint.*this one loads"):
        settings.build()


@pytest.mark.parametrize("architecture", [a for a in TinyArchitecture if a.is_joint])
def test_the_last_layer_does_not_depend_on_requested_layers(architecture: TinyArchitecture, tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(architecture, tmp_path)
    images: list[Image.Image] = random_images((40, 30), (31, 64))
    last_only: ImageEncoder = replace(settings, features=replace(settings.features, layers=())).build()
    expected: ImageFeatures[Float32Array] = settings.build().encode_images(images)
    features: ImageFeatures[Float32Array] = last_only.encode_images(images)
    assert features.embedding is not None and expected.embedding is not None
    np.testing.assert_allclose(features.global_feature, expected.global_feature, atol=1e-6)
    np.testing.assert_allclose(features.embedding, expected.embedding, atol=1e-6)
    assert last_only.is_grid_shared is architecture.is_grid_shared
