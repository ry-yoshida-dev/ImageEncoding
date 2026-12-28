from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import Float32Array
from PIL import Image
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import IMAGE_SIZE, tiny_settings

from image_encoding import (
    ClassTokenFeatures,
    CnnFeatures,
    EncoderBackend,
    EncoderLoader,
    FeatureSettings,
    GlobalOnlyFeatures,
    ImageEncoder,
    ImageFeatures,
    LayerFeatures,
    PatchTokenFeatures,
)
from image_encoding.results import TensorLayout

ROWS: int = 2
COLUMNS: int = 3


def _tensors(rows: int) -> dict[str, torch.Tensor]:
    return {
        "class_token": torch.rand(rows, 4),
        "patch_tokens": torch.rand(rows, ROWS, COLUMNS, 4),
        "layer_-2_class_token": torch.rand(rows, 4),
        "layer_-2_patch_tokens": torch.rand(rows, ROWS, COLUMNS, 4),
        ImageFeatures.EMBEDDING_NAME: torch.rand(rows, 5),
    }


def _features(rows: int) -> ImageFeatures[torch.Tensor]:
    settings: FeatureSettings = FeatureSettings(layers=(-2,))
    return EncoderBackend.CLIP.checkpoint_loader.layout(settings).arrange(_tensors(rows))


@pytest.mark.parametrize(
    ("backend", "settings", "expected"),
    [
        (EncoderBackend.RESNET, FeatureSettings(), CnnFeatures),
        (EncoderBackend.CONVNEXT, FeatureSettings(), CnnFeatures),
        (EncoderBackend.OSNET_AIN, FeatureSettings(), CnnFeatures),
        (EncoderBackend.VIT, FeatureSettings(), ClassTokenFeatures),
        (EncoderBackend.DINO, FeatureSettings(), ClassTokenFeatures),
        (EncoderBackend.CLIP, FeatureSettings(), ClassTokenFeatures),
        (EncoderBackend.SIGLIP, FeatureSettings(), PatchTokenFeatures),
        (EncoderBackend.CLIP_REID, FeatureSettings(), ClassTokenFeatures),
        (EncoderBackend.RESNET, FeatureSettings(is_local_included=False), GlobalOnlyFeatures),
        (EncoderBackend.VIT, FeatureSettings(is_local_included=False), GlobalOnlyFeatures),
    ],
)
def test_each_family_holds_its_own_arrays(
    backend: EncoderBackend, settings: FeatureSettings, expected: type[LayerFeatures[torch.Tensor]]
) -> None:
    assert backend.checkpoint_loader.layout(settings).last_type is expected


def test_feature_maps_are_averaged_into_the_global_feature() -> None:
    feature_map: torch.Tensor = torch.rand(2, 4, ROWS, COLUMNS)
    features: CnnFeatures[torch.Tensor] = CnnFeatures(feature_map)
    assert features.local_feature is feature_map
    assert features.local_feature_map is feature_map
    torch.testing.assert_close(features.global_feature, feature_map.mean(dim=(2, 3)))
    np.testing.assert_allclose(
        CnnFeatures(feature_map.numpy()).global_feature, features.global_feature.numpy(), rtol=1e-6
    )


def test_tokens_are_local_and_laid_out_on_the_grid() -> None:
    tensors: dict[str, torch.Tensor] = _tensors(2)
    grid: torch.Tensor = tensors["patch_tokens"]
    class_token: torch.Tensor = tensors["class_token"]
    last: LayerFeatures[torch.Tensor] = ClassTokenFeatures.from_model_tensors((grid, class_token))
    assert isinstance(last, ClassTokenFeatures)
    assert last.global_feature is class_token
    assert last.grid_shape == (ROWS, COLUMNS)
    torch.testing.assert_close(last.local_feature, grid.reshape(2, ROWS * COLUMNS, 4))
    torch.testing.assert_close(last.local_feature_map, grid.permute(0, 3, 1, 2))
    torch.testing.assert_close(last.to_model_tensors()[0], grid)


def test_tensors_are_listed_in_model_order() -> None:
    settings: FeatureSettings = FeatureSettings(layers=(3, -1))
    names: list[str] = list(EncoderBackend.CLIP.checkpoint_loader.layout(settings).tensor_names)
    assert names == [
        "patch_tokens",
        "class_token",
        "layer_3_patch_tokens",
        "layer_3_class_token",
        "layer_-1_patch_tokens",
        "layer_-1_class_token",
        "embedding_vector",
    ]


@pytest.mark.parametrize(
    ("backend", "is_head_included"),
    [
        (EncoderBackend.RESNET, False),
        (EncoderBackend.CONVNEXT, False),
        (EncoderBackend.VIT, False),
        (EncoderBackend.DINO, False),
        (EncoderBackend.CLIP, True),
        (EncoderBackend.SIGLIP, True),
        (EncoderBackend.OSNET_AIN, True),
        (EncoderBackend.CLIP_REID, True),
    ],
)
def test_the_global_feature_is_the_output_of_the_head(backend: EncoderBackend, is_head_included: bool) -> None:
    layout: TensorLayout = backend.checkpoint_loader.layout(FeatureSettings(is_local_included=False))
    values: dict[str, torch.Tensor] = {name: torch.rand(2, 4) for name in layout.tensor_names}
    features: ImageFeatures[torch.Tensor] = ImageFeatures.concatenate([layout.arrange(values)])
    before: torch.Tensor = values["global_feature"]
    expected: torch.Tensor = values[ImageFeatures.EMBEDDING_NAME] if is_head_included else before
    torch.testing.assert_close(features.global_feature, expected)
    torch.testing.assert_close(features.l2_normalized_global_feature, expected / expected.norm(dim=1, keepdim=True))
    torch.testing.assert_close(features.last.global_feature, before)


def test_unit_length_is_chosen_from_the_result() -> None:
    vectors: torch.Tensor = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    expected: torch.Tensor = torch.tensor([[0.6, 0.8], [0.0, 0.0]])
    features: ImageFeatures[torch.Tensor] = ImageFeatures(last=GlobalOnlyFeatures(vectors), layers={})
    assert features.global_feature is vectors
    torch.testing.assert_close(features.l2_normalized_global_feature, expected)
    arrays: Float32Array = features.to_numpy().l2_normalized_global_feature
    assert arrays.dtype == np.float32
    np.testing.assert_allclose(arrays, expected.numpy(), rtol=1e-6)


def test_refuses_repeated_layers() -> None:
    with pytest.raises(ValueError, match="repeat"):
        FeatureSettings(layers=(1, 1))


def test_features_keep_their_types_when_joined_and_copied() -> None:
    first, second = _features(2), _features(1)
    joined: ImageFeatures[torch.Tensor] = ImageFeatures.concatenate([first, second])
    assert joined.image_count == 3
    torch.testing.assert_close(joined.layer(-2).global_feature[2:], second.layer(-2).global_feature)
    arrays: ImageFeatures[Float32Array] = joined.to_numpy()
    assert isinstance(arrays.last, ClassTokenFeatures)
    assert arrays.global_feature.dtype == np.float32
    assert arrays.local_feature.shape == (3, ROWS * COLUMNS, 4)
    assert arrays.local_feature_map.shape == (3, 4, ROWS, COLUMNS)
    assert arrays.global_feature.shape == (3, 5)
    assert arrays.last.global_feature.shape == (3, 4)
    assert set(arrays.to_model_tensors()) == set(_tensors(1))
    with pytest.raises(KeyError):
        joined.layer(0)


def test_refuses_to_join_different_features() -> None:
    global_only: ImageFeatures[torch.Tensor] = ImageFeatures(last=GlobalOnlyFeatures(torch.rand(1, 4)), layers={})
    with pytest.raises(ValueError):
        ImageFeatures.concatenate([_features(1), global_only])
    with pytest.raises(ValueError):
        ImageFeatures.concatenate([])


def test_features_left_out_are_refused_by_name() -> None:
    features: ImageFeatures[torch.Tensor] = ImageFeatures(last=GlobalOnlyFeatures(torch.rand(1, 4)), layers={})
    with pytest.raises(ValueError, match="is_local_included"):
        _ = features.local_feature
    with pytest.raises(ValueError, match="is_local_included"):
        _ = features.local_feature_map


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        (TinyArchitecture.CONVNEXT, CnnFeatures),
        (TinyArchitecture.CLIP, ClassTokenFeatures),
        (TinyArchitecture.SIGLIP, PatchTokenFeatures),
    ],
)
def test_layers_hold_what_the_family_yields(
    architecture: TinyArchitecture, expected: type[LayerFeatures[Float32Array]], tmp_path: Path
) -> None:
    features: ImageFeatures[Float32Array] = EncoderLoader.load(
        tiny_settings(architecture, tmp_path, FeatureSettings(layers=(1,)))
    ).encode_images(random_images((40, 30)))
    layer: LayerFeatures[Float32Array] = features.layer(1)
    assert type(layer) is expected
    if not isinstance(layer, ClassTokenFeatures):
        np.testing.assert_allclose(layer.global_feature, layer.local_feature_map.mean(axis=(2, 3)), atol=1e-5)


@pytest.mark.parametrize("architecture", [TinyArchitecture.RESNET, TinyArchitecture.CLIP, TinyArchitecture.SIGLIP])
def test_leaving_out_local_features_keeps_the_global_ones(architecture: TinyArchitecture, tmp_path: Path) -> None:
    images: list[Image.Image] = random_images((40, 30), (32, 32))
    whole, global_only = (
        EncoderLoader.load(
            tiny_settings(architecture, tmp_path, FeatureSettings(layers=(1,), is_local_included=is_local_included))
        ).encode_images(images)
        for is_local_included in (True, False)
    )
    np.testing.assert_allclose(global_only.global_feature, whole.global_feature, atol=1e-5)
    np.testing.assert_allclose(global_only.layer(1).global_feature, whole.layer(1).global_feature, atol=1e-5)


def test_refuses_layers_out_of_range(tmp_path: Path) -> None:
    with pytest.raises(IndexError):
        EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path, FeatureSettings(layers=(3,))))


@pytest.mark.parametrize("architecture", [TinyArchitecture.VIT, TinyArchitecture.CLIP])
def test_global_features_do_not_keep_the_patch_tokens_in_memory(architecture: TinyArchitecture, tmp_path: Path) -> None:
    settings: FeatureSettings = FeatureSettings(layers=(0, 1), is_local_included=False)
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(architecture, tmp_path, settings))
    pixels: torch.Tensor = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    for name, values in encoder.model.run_tensors({"pixel_values": pixels}).items():
        assert values.untyped_storage().nbytes() == values.nbytes, name


@pytest.mark.parametrize("architecture", [TinyArchitecture.RESNET, TinyArchitecture.VIT])
def test_arrays_share_no_memory(architecture: TinyArchitecture, tmp_path: Path) -> None:
    # Both numbers name the last layer.
    settings: FeatureSettings = FeatureSettings(layers=(2, -1))
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(architecture, tmp_path, settings))
    (streamed,) = encoder.iter_encode_images(random_images((40, 30)))
    tensors: ImageFeatures[torch.Tensor] = encoder.encode_tensors(random_images((40, 30)))
    for arrays in (streamed, tensors.to_numpy()):
        for values in arrays.to_model_tensors().values():
            values[:] = 0.0
            assert sum(not other.any() for other in arrays.to_model_tensors().values()) == 1
            values[:] = 1.0
    assert not any(bool((values == 1.0).all()) for values in tensors.to_model_tensors().values())
