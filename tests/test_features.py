from pathlib import Path

import numpy as np
import pytest
import torch
from array_type import Float32Array
from PIL import Image
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import tiny_settings

from image_encoding import FeatureExtraction, FeatureKind, FeatureOutput, GlobalPooling, ImageFeatures, LayerFeatures


def _features(rows: int, *, is_local_included: bool = True) -> ImageFeatures[torch.Tensor]:
    local: torch.Tensor | None = torch.rand(rows, 4, 2, 2) if is_local_included else None
    return ImageFeatures(
        global_feature=torch.rand(rows, 4),
        local_feature=local,
        embedding=None,
        layers=(LayerFeatures(layer=-2, global_feature=torch.rand(rows, 4), local_feature=local),),
    )


def test_outputs_are_listed_in_model_order() -> None:
    names: list[str] = [output.name for output in FeatureExtraction(layers=(3, -1)).outputs(is_embedding_included=True)]
    assert names == [
        "global_feature",
        "local_feature",
        "joint_embedding",
        "layer_3_global_feature",
        "layer_3_local_feature",
        "layer_-1_global_feature",
        "layer_-1_local_feature",
    ]


def test_refuses_invalid_extractions() -> None:
    with pytest.raises(ValueError, match="repeat"):
        FeatureExtraction(layers=(1, 1))
    with pytest.raises(ValueError, match="head"):
        FeatureExtraction(layer_global_pooling=GlobalPooling.HEAD)
    with pytest.raises(ValueError, match="positive"):
        FeatureExtraction(generalized_mean_power=0.0)


def test_features_survive_a_round_trip_through_outputs() -> None:
    first, second = _features(2), _features(1)
    joined: ImageFeatures[torch.Tensor] = ImageFeatures.concatenate([first, second])
    assert joined.image_count == 3
    torch.testing.assert_close(joined.layer(-2).global_feature[2:], second.layer(-2).global_feature)
    arrays: ImageFeatures[Float32Array] = joined.to_numpy()
    assert arrays.global_feature.dtype == np.float32
    assert set(arrays.to_outputs()) == {
        FeatureOutput(FeatureKind.GLOBAL_FEATURE),
        FeatureOutput(FeatureKind.LOCAL_FEATURE),
        FeatureOutput(FeatureKind.GLOBAL_FEATURE, -2),
        FeatureOutput(FeatureKind.LOCAL_FEATURE, -2),
    }
    with pytest.raises(KeyError):
        joined.layer(0)


def test_refuses_to_join_different_features() -> None:
    with pytest.raises(ValueError):
        ImageFeatures.concatenate([_features(1), _features(1, is_local_included=False)])
    with pytest.raises(ValueError):
        ImageFeatures.concatenate([])


def test_poolings_summarize_the_grid(tmp_path: Path) -> None:
    images: list[Image.Image] = random_images((40, 30), (32, 32))
    pooled: dict[GlobalPooling, ImageFeatures[Float32Array]] = {}
    for pooling in GlobalPooling:
        extraction: FeatureExtraction = FeatureExtraction(global_pooling=pooling)
        pooled[pooling] = tiny_settings(TinyArchitecture.VIT, tmp_path, extraction).build().encode_images(images)
    grid: Float32Array | None = pooled[GlobalPooling.MEAN].local_feature
    assert grid is not None
    np.testing.assert_allclose(pooled[GlobalPooling.MEAN].global_feature, grid.mean(axis=(2, 3)), atol=1e-5)
    np.testing.assert_allclose(pooled[GlobalPooling.MAX].global_feature, grid.max(axis=(2, 3)), atol=1e-5)
    np.testing.assert_allclose(
        pooled[GlobalPooling.GENERALIZED_MEAN].global_feature,
        np.power(np.power(np.maximum(grid, 1e-6), 3).mean(axis=(2, 3)), 1 / 3),
        atol=1e-4,
    )
    np.testing.assert_array_equal(
        pooled[GlobalPooling.HEAD].global_feature, pooled[GlobalPooling.CLASS_TOKEN].global_feature
    )


def test_refuses_layers_out_of_range(tmp_path: Path) -> None:
    with pytest.raises(IndexError):
        tiny_settings(TinyArchitecture.VIT, tmp_path, FeatureExtraction(layers=(3,))).build()
