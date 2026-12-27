from typing import override

import torch

from image_encoding import ClassTokenFeatures, CnnFeatures, EncoderBackend, FeatureSettings, PatchTokenFeatures
from image_encoding.backends.cnn.feature_map_model import FeatureMapImageModel


class HalfPrecisionModel(FeatureMapImageModel):
    @override
    def _feature_maps_and_embedding(
        self, pixel_values: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor | None]:
        return (pixel_values.half(),), None


def test_tokens_and_feature_maps_agree_on_the_same_grid() -> None:
    feature_map: torch.Tensor = torch.randn(2, 5, 3, 4)
    cnn: CnnFeatures[torch.Tensor] = CnnFeatures(feature_map)
    vit: PatchTokenFeatures[torch.Tensor] = PatchTokenFeatures(feature_map.flatten(start_dim=2).transpose(1, 2), (3, 4))
    torch.testing.assert_close(vit.local_feature_map, cnn.local_feature_map)
    torch.testing.assert_close(vit.global_feature, cnn.global_feature)


def test_padding_is_not_pooled() -> None:
    patches: torch.Tensor = torch.randn(1, 3, 5)
    tokens: torch.Tensor = torch.cat([patches, torch.full((1, 2, 5), 100.0)], dim=1)
    mask: torch.Tensor = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
    expected: torch.Tensor = PatchTokenFeatures(patches, (1, 3)).global_feature
    torch.testing.assert_close(PatchTokenFeatures(tokens, (1, 5), mask=mask).global_feature, expected)
    torch.testing.assert_close(
        torch.from_numpy(PatchTokenFeatures(tokens.numpy(), (1, 5), mask=mask.numpy()).global_feature), expected
    )


def test_the_class_token_is_global() -> None:
    class_token: torch.Tensor = torch.randn(2, 5)
    assert ClassTokenFeatures(torch.randn(2, 4, 5), (2, 2), class_token).global_feature is class_token


def test_half_precision_models_are_pooled_in_float32() -> None:
    settings: FeatureSettings = FeatureSettings(is_local_included=False)
    model: HalfPrecisionModel = HalfPrecisionModel(EncoderBackend.RESNET.checkpoint_loader.layout(settings), 1)
    pixels: torch.Tensor = torch.randn(1, 3, 8, 8)
    (global_feature,) = model(pixels)
    torch.testing.assert_close(global_feature, pixels.half().float().mean(dim=(2, 3)))
