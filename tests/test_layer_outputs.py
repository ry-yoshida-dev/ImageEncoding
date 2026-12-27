import torch

from image_encoding import FeatureKind
from image_encoding.backends.cnn import FeatureMapLayerOutput
from image_encoding.backends.vision_transformer import ClassTokenLayerOutput, TokenLayerOutput

POWER: float = 3.0


def _tokens(feature_map: torch.Tensor) -> TokenLayerOutput:
    return TokenLayerOutput(
        patch_tokens=feature_map.flatten(start_dim=2).transpose(1, 2),
        grid_shape=(feature_map.shape[2], feature_map.shape[3]),
        mask=None,
    )


def test_tokens_and_feature_maps_agree_on_the_same_grid() -> None:
    feature_map: torch.Tensor = torch.randn(2, 5, 3, 4)
    cnn: FeatureMapLayerOutput = FeatureMapLayerOutput(feature_map)
    vit: TokenLayerOutput = _tokens(feature_map)
    torch.testing.assert_close(
        vit.tensors()[FeatureKind.PATCH_TOKENS].permute(0, 3, 1, 2), cnn.tensors()[FeatureKind.FEATURE_MAP]
    )
    torch.testing.assert_close(vit.mean(), cnn.mean())
    torch.testing.assert_close(vit.maximum(), cnn.maximum())
    torch.testing.assert_close(vit.generalized_mean(POWER), cnn.generalized_mean(POWER))


def test_only_layers_with_a_class_token_hold_one() -> None:
    patches: torch.Tensor = torch.randn(2, 4, 5)
    class_token: torch.Tensor = torch.randn(2, 5)
    layer: ClassTokenLayerOutput = ClassTokenLayerOutput(patches, (2, 2), None, class_token=class_token)
    assert layer.tensors()[FeatureKind.CLASS_TOKEN] is class_token
    assert set(TokenLayerOutput(patches, (2, 2), None).tensors()) == {FeatureKind.PATCH_TOKENS}


def test_padding_is_not_pooled() -> None:
    patches: torch.Tensor = torch.randn(1, 3, 5)
    padding: torch.Tensor = torch.full((1, 2, 5), 100.0)
    padded: TokenLayerOutput = TokenLayerOutput(
        patch_tokens=torch.cat([patches, padding], dim=1),
        grid_shape=(1, 5),
        mask=torch.tensor([[True, True, True, False, False]]),
    )
    alone: TokenLayerOutput = TokenLayerOutput(patches, (1, 3), None)
    torch.testing.assert_close(padded.mean(), alone.mean())
    torch.testing.assert_close(padded.maximum(), alone.maximum())
    torch.testing.assert_close(padded.generalized_mean(POWER), alone.generalized_mean(POWER))


def test_half_precision_layers_are_pooled_in_float32() -> None:
    feature_map: torch.Tensor = torch.randn(1, 2, 2, 2).half()
    for layer in (FeatureMapLayerOutput(feature_map), _tokens(feature_map)):
        for values in (layer.mean(), layer.maximum(), layer.generalized_mean(POWER)):
            assert values.dtype == torch.float32
