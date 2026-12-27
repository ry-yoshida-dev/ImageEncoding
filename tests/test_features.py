from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import Float32Array
from PIL import Image
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import tiny_settings

from image_encoding import (
    ClassTokenFeatures,
    CnnFeatures,
    EncoderBackend,
    FeatureSettings,
    GlobalOnlyFeatures,
    ImageFeatures,
    JointImageFeatures,
    LayerFeatures,
    ModelTensor,
    PooledCnnFeatures,
    PooledTokenFeatures,
    TensorKind,
)

ROWS: int = 2
COLUMNS: int = 3


def _tensors(rows: int) -> dict[ModelTensor, torch.Tensor]:
    return {
        ModelTensor(TensorKind.CLASS_TOKEN): torch.rand(rows, 4),
        ModelTensor(TensorKind.PATCH_TOKENS): torch.rand(rows, ROWS, COLUMNS, 4),
        ModelTensor(TensorKind.CLASS_TOKEN, -2): torch.rand(rows, 4),
        ModelTensor(TensorKind.PATCH_TOKENS, -2): torch.rand(rows, ROWS, COLUMNS, 4),
        ModelTensor(TensorKind.EMBEDDING): torch.rand(rows, 5),
    }


def _features(rows: int) -> ImageFeatures[torch.Tensor]:
    settings: FeatureSettings = FeatureSettings(layers=(-2,))
    return EncoderBackend.CLIP.parameters_type().layout(settings).arrange(_tensors(rows))


@pytest.mark.parametrize(
    ("backend", "settings", "expected"),
    [
        (EncoderBackend.RESNET, FeatureSettings(), CnnFeatures),
        (EncoderBackend.RESNET, FeatureSettings(is_l2_normalized=True), PooledCnnFeatures),
        (EncoderBackend.CONVNEXT, FeatureSettings(), PooledCnnFeatures),
        (EncoderBackend.OSNET_AIN, FeatureSettings(), PooledCnnFeatures),
        (EncoderBackend.VIT, FeatureSettings(), ClassTokenFeatures),
        (EncoderBackend.DINO, FeatureSettings(), ClassTokenFeatures),
        (EncoderBackend.CLIP, FeatureSettings(), ClassTokenFeatures),
        (EncoderBackend.VIT, FeatureSettings(is_l2_normalized=True), PooledTokenFeatures),
        (EncoderBackend.SIGLIP, FeatureSettings(), PooledTokenFeatures),
        (EncoderBackend.CLIP_REID, FeatureSettings(), PooledTokenFeatures),
        (EncoderBackend.RESNET, FeatureSettings(is_local_included=False), GlobalOnlyFeatures),
        (EncoderBackend.VIT, FeatureSettings(is_local_included=False), GlobalOnlyFeatures),
    ],
)
def test_each_family_holds_its_own_arrays(
    backend: EncoderBackend, settings: FeatureSettings, expected: type[LayerFeatures[torch.Tensor]]
) -> None:
    assert backend.parameters_type().layout(settings).last_type is expected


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
    tensors: dict[ModelTensor, torch.Tensor] = _tensors(2)
    grid: torch.Tensor = tensors[ModelTensor(TensorKind.PATCH_TOKENS)]
    class_token: torch.Tensor = tensors[ModelTensor(TensorKind.CLASS_TOKEN)]
    last: LayerFeatures[torch.Tensor] = ClassTokenFeatures.from_model_tensors(
        {TensorKind.CLASS_TOKEN: class_token, TensorKind.PATCH_TOKENS: grid}
    )
    assert isinstance(last, ClassTokenFeatures)
    assert last.global_feature is class_token
    assert last.grid_shape == (ROWS, COLUMNS)
    torch.testing.assert_close(last.local_feature, grid.reshape(2, ROWS * COLUMNS, 4))
    torch.testing.assert_close(last.local_feature_map, grid.permute(0, 3, 1, 2))
    torch.testing.assert_close(last.to_model_tensors()[TensorKind.PATCH_TOKENS], grid)


def test_tensors_are_listed_in_model_order() -> None:
    settings: FeatureSettings = FeatureSettings(layers=(3, -1))
    names: list[str] = [tensor.name for tensor in EncoderBackend.CLIP.parameters_type().layout(settings).tensors]
    assert names == [
        "class_token",
        "patch_tokens",
        "layer_3_class_token",
        "layer_3_patch_tokens",
        "layer_-1_class_token",
        "layer_-1_patch_tokens",
        "joint_embedding",
    ]


def test_refuses_repeated_layers() -> None:
    with pytest.raises(ValueError, match="repeat"):
        FeatureSettings(layers=(1, 1))


def test_features_keep_their_types_when_joined_and_copied() -> None:
    first, second = _features(2), _features(1)
    joined: ImageFeatures[torch.Tensor] = ImageFeatures.concatenate([first, second])
    assert joined.image_count == 3
    torch.testing.assert_close(joined.layer(-2).global_feature[2:], second.layer(-2).global_feature)
    arrays: ImageFeatures[Float32Array] = joined.to_numpy()
    assert isinstance(arrays, JointImageFeatures) and isinstance(arrays.last, ClassTokenFeatures)
    assert arrays.global_feature.dtype == np.float32
    assert arrays.local_feature.shape == (3, ROWS * COLUMNS, 4)
    assert arrays.local_feature_map.shape == (3, 4, ROWS, COLUMNS)
    assert arrays.embedding.shape == (3, 5)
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
    with pytest.raises(ValueError, match="joint"):
        _ = features.embedding


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        (TinyArchitecture.CONVNEXT, CnnFeatures),
        (TinyArchitecture.CLIP, ClassTokenFeatures),
        (TinyArchitecture.SIGLIP, PooledTokenFeatures),
    ],
)
def test_only_the_last_layer_has_the_head_of_the_model(
    architecture: TinyArchitecture, expected: type[LayerFeatures[Float32Array]], tmp_path: Path
) -> None:
    features: ImageFeatures[Float32Array] = (
        tiny_settings(architecture, tmp_path, FeatureSettings(layers=(1,)))
        .build()
        .encode_images(random_images((40, 30)))
    )
    layer: LayerFeatures[Float32Array] = features.layer(1)
    assert type(layer) is expected
    if not isinstance(layer, ClassTokenFeatures):
        np.testing.assert_allclose(layer.global_feature, layer.local_feature_map.mean(axis=(2, 3)), atol=1e-5)


@pytest.mark.parametrize("architecture", [TinyArchitecture.RESNET, TinyArchitecture.CLIP, TinyArchitecture.SIGLIP])
def test_leaving_out_local_features_keeps_the_global_ones(architecture: TinyArchitecture, tmp_path: Path) -> None:
    images: list[Image.Image] = random_images((40, 30), (32, 32))
    whole, global_only = (
        tiny_settings(architecture, tmp_path, FeatureSettings(layers=(1,), is_local_included=is_local_included))
        .build()
        .encode_images(images)
        for is_local_included in (True, False)
    )
    np.testing.assert_allclose(global_only.global_feature, whole.global_feature, atol=1e-5)
    np.testing.assert_allclose(global_only.layer(1).global_feature, whole.layer(1).global_feature, atol=1e-5)


def test_refuses_layers_out_of_range(tmp_path: Path) -> None:
    with pytest.raises(IndexError):
        tiny_settings(TinyArchitecture.VIT, tmp_path, FeatureSettings(layers=(3,))).build()
