import torch

from image_encoding import TensorKind
from image_encoding.backends.cnn import FeatureMapLayer
from image_encoding.backends.vision_transformer import ClassTokenLayer, TokenLayer


def _tokens(feature_map: torch.Tensor) -> TokenLayer:
    return TokenLayer(
        patch_tokens=feature_map.flatten(start_dim=2).transpose(1, 2),
        grid_shape=(feature_map.shape[2], feature_map.shape[3]),
        mask=None,
    )


def test_tokens_and_feature_maps_agree_on_the_same_grid() -> None:
    feature_map: torch.Tensor = torch.randn(2, 5, 3, 4)
    cnn: FeatureMapLayer = FeatureMapLayer(feature_map)
    vit: TokenLayer = _tokens(feature_map)
    torch.testing.assert_close(
        vit.tensors()[TensorKind.PATCH_TOKENS].permute(0, 3, 1, 2), cnn.tensors()[TensorKind.FEATURE_MAP]
    )
    torch.testing.assert_close(vit.global_feature(), cnn.global_feature())


def test_only_layers_with_a_class_token_hold_one() -> None:
    patches: torch.Tensor = torch.randn(2, 4, 5)
    class_token: torch.Tensor = torch.randn(2, 5)
    layer: ClassTokenLayer = ClassTokenLayer(patches, (2, 2), None, class_token=class_token)
    assert layer.tensors()[TensorKind.CLASS_TOKEN] is class_token
    torch.testing.assert_close(layer.global_feature(), class_token)
    assert set(TokenLayer(patches, (2, 2), None).tensors()) == {TensorKind.PATCH_TOKENS}


def test_padding_is_not_pooled() -> None:
    patches: torch.Tensor = torch.randn(1, 3, 5)
    padding: torch.Tensor = torch.full((1, 2, 5), 100.0)
    padded: TokenLayer = TokenLayer(
        patch_tokens=torch.cat([patches, padding], dim=1),
        grid_shape=(1, 5),
        mask=torch.tensor([[True, True, True, False, False]]),
    )
    alone: TokenLayer = TokenLayer(patches, (1, 3), None)
    torch.testing.assert_close(padded.global_feature(), alone.global_feature())


def test_half_precision_layers_give_global_features_in_float32() -> None:
    feature_map: torch.Tensor = torch.randn(1, 2, 2, 2).half()
    for layer in (FeatureMapLayer(feature_map), _tokens(feature_map)):
        assert layer.global_feature().dtype == torch.float32
