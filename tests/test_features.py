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
    FeatureExtraction,
    FeatureKind,
    FeatureOutput,
    GlobalOnlyFeatures,
    GlobalPooling,
    ImageFeatures,
    JointImageFeatures,
    LayerFeatures,
    PooledCnnFeatures,
    PooledTokenFeatures,
)

ROWS: int = 2
COLUMNS: int = 3


def _outputs(rows: int) -> dict[FeatureOutput, torch.Tensor]:
    return {
        FeatureOutput(FeatureKind.CLASS_TOKEN): torch.rand(rows, 4),
        FeatureOutput(FeatureKind.PATCH_TOKENS): torch.rand(rows, ROWS, COLUMNS, 4),
        FeatureOutput(FeatureKind.CLASS_TOKEN, -2): torch.rand(rows, 4),
        FeatureOutput(FeatureKind.PATCH_TOKENS, -2): torch.rand(rows, ROWS, COLUMNS, 4),
        FeatureOutput(FeatureKind.EMBEDDING): torch.rand(rows, 5),
    }


def _features(rows: int) -> ImageFeatures[torch.Tensor]:
    extraction: FeatureExtraction = FeatureExtraction(layers=(-2,), layer_global_pooling=GlobalPooling.CLASS_TOKEN)
    return EncoderBackend.CLIP.parameters_type().layout(extraction).arrange(_outputs(rows))


@pytest.mark.parametrize(
    ("backend", "extraction", "expected"),
    [
        (EncoderBackend.RESNET, FeatureExtraction(), CnnFeatures),
        (EncoderBackend.RESNET, FeatureExtraction(is_l2_normalized=True), PooledCnnFeatures),
        (EncoderBackend.RESNET, FeatureExtraction(global_pooling=GlobalPooling.MAX), PooledCnnFeatures),
        (EncoderBackend.CONVNEXT, FeatureExtraction(), PooledCnnFeatures),
        (EncoderBackend.CONVNEXT, FeatureExtraction(global_pooling=GlobalPooling.MEAN), CnnFeatures),
        (EncoderBackend.OSNET_AIN, FeatureExtraction(), PooledCnnFeatures),
        (EncoderBackend.VIT, FeatureExtraction(), ClassTokenFeatures),
        (EncoderBackend.DINO, FeatureExtraction(), ClassTokenFeatures),
        (EncoderBackend.CLIP, FeatureExtraction(), ClassTokenFeatures),
        (EncoderBackend.VIT, FeatureExtraction(global_pooling=GlobalPooling.MEAN), PooledTokenFeatures),
        (EncoderBackend.SIGLIP, FeatureExtraction(), PooledTokenFeatures),
        (EncoderBackend.CLIP_REID, FeatureExtraction(), PooledTokenFeatures),
        (EncoderBackend.RESNET, FeatureExtraction(is_local_included=False), GlobalOnlyFeatures),
        (EncoderBackend.VIT, FeatureExtraction(is_local_included=False), GlobalOnlyFeatures),
    ],
)
def test_each_family_holds_its_own_arrays(
    backend: EncoderBackend, extraction: FeatureExtraction, expected: type[LayerFeatures[torch.Tensor]]
) -> None:
    assert backend.parameters_type().layout(extraction).last_type is expected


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
    outputs: dict[FeatureOutput, torch.Tensor] = _outputs(2)
    grid: torch.Tensor = outputs[FeatureOutput(FeatureKind.PATCH_TOKENS)]
    class_token: torch.Tensor = outputs[FeatureOutput(FeatureKind.CLASS_TOKEN)]
    last: LayerFeatures[torch.Tensor] = ClassTokenFeatures.from_outputs(
        {FeatureKind.CLASS_TOKEN: class_token, FeatureKind.PATCH_TOKENS: grid}
    )
    assert isinstance(last, ClassTokenFeatures)
    assert last.global_feature is class_token
    assert last.grid_shape == (ROWS, COLUMNS)
    torch.testing.assert_close(last.local_feature, grid.reshape(2, ROWS * COLUMNS, 4))
    torch.testing.assert_close(last.local_feature_map, grid.permute(0, 3, 1, 2))
    torch.testing.assert_close(last.to_outputs()[FeatureKind.PATCH_TOKENS], grid)


def test_outputs_are_listed_in_model_order() -> None:
    extraction: FeatureExtraction = FeatureExtraction(layers=(3, -1))
    names: list[str] = [output.name for output in EncoderBackend.CLIP.parameters_type().layout(extraction).outputs]
    assert names == [
        "class_token",
        "patch_tokens",
        "layer_3_global_feature",
        "layer_3_patch_tokens",
        "layer_-1_global_feature",
        "layer_-1_patch_tokens",
        "joint_embedding",
    ]


def test_refuses_invalid_extractions() -> None:
    with pytest.raises(ValueError, match="repeat"):
        FeatureExtraction(layers=(1, 1))
    with pytest.raises(ValueError, match="head"):
        FeatureExtraction(layer_global_pooling=GlobalPooling.HEAD)
    with pytest.raises(ValueError, match="positive"):
        FeatureExtraction(generalized_mean_power=0.0)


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
    assert set(arrays.to_outputs()) == set(_outputs(1))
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


@pytest.mark.parametrize("architecture", [TinyArchitecture.RESNET, TinyArchitecture.VIT])
def test_poolings_summarize_the_grid(architecture: TinyArchitecture, tmp_path: Path) -> None:
    images: list[Image.Image] = random_images((40, 30), (32, 32))
    poolings: list[GlobalPooling] = [
        pooling
        for pooling in GlobalPooling
        if pooling is not GlobalPooling.CLASS_TOKEN or architecture.backend.parameters_type.IS_CLASS_TOKEN_INCLUDED
    ]
    pooled: dict[GlobalPooling, ImageFeatures[Float32Array]] = {}
    for pooling in poolings:
        extraction: FeatureExtraction = FeatureExtraction(global_pooling=pooling)
        pooled[pooling] = tiny_settings(architecture, tmp_path, extraction).build().encode_images(images)
    grid: Float32Array = pooled[GlobalPooling.MEAN].local_feature_map
    np.testing.assert_allclose(pooled[GlobalPooling.MEAN].global_feature, grid.mean(axis=(2, 3)), atol=1e-5)
    np.testing.assert_allclose(pooled[GlobalPooling.MAX].global_feature, grid.max(axis=(2, 3)), atol=1e-5)
    np.testing.assert_allclose(
        pooled[GlobalPooling.GENERALIZED_MEAN].global_feature,
        np.power(np.power(np.maximum(grid, 1e-6), 3).mean(axis=(2, 3)), 1 / 3),
        atol=1e-4,
    )
    head: GlobalPooling = architecture.backend.parameters_type.HEAD_POOLING
    np.testing.assert_array_equal(pooled[GlobalPooling.HEAD].global_feature, pooled[head].global_feature)


@pytest.mark.parametrize("architecture", [TinyArchitecture.RESNET, TinyArchitecture.CLIP, TinyArchitecture.SIGLIP])
def test_leaving_out_local_features_keeps_the_global_ones(architecture: TinyArchitecture, tmp_path: Path) -> None:
    images: list[Image.Image] = random_images((40, 30), (32, 32))
    whole, global_only = (
        tiny_settings(architecture, tmp_path, FeatureExtraction(layers=(1,), is_local_included=is_local_included))
        .build()
        .encode_images(images)
        for is_local_included in (True, False)
    )
    np.testing.assert_allclose(global_only.global_feature, whole.global_feature, atol=1e-5)
    np.testing.assert_allclose(global_only.layer(1).global_feature, whole.layer(1).global_feature, atol=1e-5)


def test_refuses_layers_out_of_range(tmp_path: Path) -> None:
    with pytest.raises(IndexError):
        tiny_settings(TinyArchitecture.VIT, tmp_path, FeatureExtraction(layers=(3,))).build()
