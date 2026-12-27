from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import pytest
import torch
from array_type import Float32Array
from assertions import assert_close
from PIL import Image
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import (
    BLOCK_COUNT,
    IMAGE_SIZE,
    PATCH_SIZE,
    tiny_image_processor,
    tiny_model,
    tiny_settings,
)
from transformers import (
    AutoTokenizer,
    CLIPModel,
    ConvNextModel,
    ConvNextV2Model,
    Dinov2Model,
    Dinov2WithRegistersModel,
    DINOv3ViTModel,
    MetaClip2Model,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ResNetModel,
    Siglip2Model,
    SiglipModel,
    ViTModel,
)
from transformers.modeling_outputs import BaseModelOutputWithPooling, BaseModelOutputWithPoolingAndNoAttention

from image_encoding import (
    EncoderBackend,
    EncoderSettings,
    FeatureExtraction,
    GlobalPooling,
    ImageEncoder,
    ImageFeatures,
)

IMAGE_SIZES: tuple[tuple[int, int], ...] = ((40, 30), (64, 20), (33, 90))
CNNS: tuple[TinyArchitecture, ...] = tuple(
    architecture for architecture in TinyArchitecture if architecture.backend is EncoderBackend.CONVOLUTIONAL
)
SHARED_GRID_TRANSFORMERS: tuple[TinyArchitecture, ...] = tuple(
    architecture for architecture in TinyArchitecture if architecture not in CNNS and architecture.is_grid_shared
)


def _pixels(architecture: TinyArchitecture) -> dict[str, torch.Tensor]:
    features: Mapping[str, object] = cast(
        Mapping[str, object],
        tiny_image_processor(architecture)(images=random_images(*IMAGE_SIZES), return_tensors="pt"),
    )
    return {name: values for name, values in features.items() if isinstance(values, torch.Tensor)}


def _pooler_output(model: Callable[..., object], arrays: Mapping[str, torch.Tensor]) -> torch.Tensor:
    output: object = model(**arrays)
    assert isinstance(output, BaseModelOutputWithPooling)
    pooled: torch.Tensor | None = output.pooler_output
    assert isinstance(pooled, torch.Tensor)
    return pooled


def _final_norm(model: PreTrainedModel) -> torch.nn.Module:
    match model:
        case ViTModel() | Dinov2Model() | Dinov2WithRegistersModel():
            return model.get_submodule("layernorm")
        case DINOv3ViTModel():
            return model.get_submodule("norm")
        case CLIPModel() | MetaClip2Model() | SiglipModel() | Siglip2Model():
            return model.get_submodule("vision_model.post_layernorm")
        case _:
            raise TypeError(type(model))


@pytest.mark.parametrize("architecture", CNNS)
def test_cnn_layers_are_the_feature_maps_of_the_model(architecture: TinyArchitecture, tmp_path: Path) -> None:
    features: ImageFeatures[Float32Array] = (
        tiny_settings(architecture, tmp_path).build().encode_images(random_images(*IMAGE_SIZES))
    )
    model: PreTrainedModel = tiny_model(architecture).eval()
    assert isinstance(model, (ResNetModel, ConvNextModel, ConvNextV2Model))
    with torch.inference_mode():
        reference: BaseModelOutputWithPoolingAndNoAttention = model(**_pixels(architecture), output_hidden_states=True)
    assert reference.pooler_output is not None and reference.hidden_states is not None
    assert_close(features.global_feature, reference.pooler_output.flatten(1), 1e-5)
    assert_close(features.local_feature, reference.hidden_states[-1], 1e-5)
    for layer in (0, 1, -1):
        assert_close(features.layer(layer).local_feature, reference.hidden_states[layer], 1e-5)
        assert_close(features.layer(layer).global_feature, reference.hidden_states[layer].mean(dim=(2, 3)), 1e-5)


@pytest.mark.parametrize("is_layer_normalized", [True, False])
@pytest.mark.parametrize("architecture", SHARED_GRID_TRANSFORMERS)
def test_transformer_layers_split_into_class_token_and_grid(
    architecture: TinyArchitecture, is_layer_normalized: bool, tmp_path: Path
) -> None:
    is_class_token_included: bool = architecture.backend.parameters_type.IS_CLASS_TOKEN_INCLUDED
    extraction: FeatureExtraction = FeatureExtraction(
        layers=(0, 1, -1),
        layer_global_pooling=GlobalPooling.CLASS_TOKEN if is_class_token_included else GlobalPooling.MEAN,
    )
    settings: EncoderSettings = tiny_settings(
        architecture, tmp_path, extraction, {"is_layer_normalized": is_layer_normalized}
    )
    features: ImageFeatures[Float32Array] = settings.build().encode_images(random_images(*IMAGE_SIZES))
    model: PreTrainedModel = tiny_model(architecture).eval()
    vision: torch.nn.Module = (
        model.vision_model if isinstance(model, (CLIPModel, MetaClip2Model, SiglipModel)) else model
    )
    norm: torch.nn.Module = _final_norm(model)
    with torch.inference_mode():
        states: tuple[torch.Tensor, ...] = vision(**_pixels(architecture), output_hidden_states=True).hidden_states
        last: torch.Tensor = norm(states[-1])
        requested: list[torch.Tensor] = [
            norm(states[layer]) if is_layer_normalized else states[layer] for layer in (0, 1, -1)
        ]
    assert len(states) == BLOCK_COUNT + 1
    leading: int = 1 + architecture.register_count if is_class_token_included else 0
    side: int = IMAGE_SIZE // PATCH_SIZE
    for tokens, local_feature in zip(
        [last, *requested], [features.local_feature, *(layer.local_feature for layer in features.layers)], strict=True
    ):
        assert local_feature is not None
        for row in range(side):
            for column in range(side):
                assert_close(local_feature[:, :, row, column], tokens[:, leading + row * side + column], 1e-5)
    for tokens, layer in zip(requested, features.layers, strict=True):
        expected: torch.Tensor = tokens[:, 0] if is_class_token_included else tokens.mean(dim=1)
        assert_close(layer.global_feature, expected, 1e-5)
    if is_class_token_included:
        assert_close(features.global_feature, last[:, 0], 1e-5)


@pytest.mark.parametrize("architecture", [a for a in TinyArchitecture if a.is_joint])
def test_joint_embeddings_are_those_of_the_model(architecture: TinyArchitecture, tmp_path: Path) -> None:
    encoder: ImageEncoder = tiny_settings(architecture, tmp_path).build()
    texts: list[str] = ["a photo of a cat", "dog"]
    embedding: Float32Array | None = encoder.encode_images(random_images(*IMAGE_SIZES)).embedding
    assert encoder.text_encoder is not None
    text_embeddings: Float32Array = encoder.text_encoder.encode(texts)
    model: PreTrainedModel = tiny_model(architecture).eval()
    assert isinstance(model, (CLIPModel, MetaClip2Model, SiglipModel, Siglip2Model))
    tokenizer: PreTrainedTokenizerBase = cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(tmp_path))
    tokens: Mapping[str, torch.Tensor] = cast(
        Mapping[str, torch.Tensor], tokenizer(texts, padding="max_length", max_length=16, return_tensors="pt")
    )
    arrays: dict[str, torch.Tensor] = {"input_ids": tokens["input_ids"]}
    if isinstance(model, (CLIPModel, MetaClip2Model)):
        arrays["attention_mask"] = tokens["attention_mask"]
    with torch.inference_mode():
        images: torch.Tensor = _pooler_output(
            cast(Callable[..., object], model.get_image_features), _pixels(architecture)
        )
        references: torch.Tensor = _pooler_output(cast(Callable[..., object], model.get_text_features), arrays)
    assert_close(embedding, images, 1e-5)
    assert_close(text_embeddings, references, 1e-5)


@pytest.mark.parametrize("architecture", [a for a in TinyArchitecture if a.is_joint])
def test_patch_mean_ignores_attention_and_padding(architecture: TinyArchitecture, tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(architecture, tmp_path, parameters={"embedding_pooling": "patch_mean"})
    embedding: Float32Array | None = settings.build().encode_images(random_images(*IMAGE_SIZES)).embedding
    model: PreTrainedModel = tiny_model(architecture).eval()
    pixels: dict[str, torch.Tensor] = _pixels(architecture)
    assert embedding is not None
    with torch.inference_mode():
        if isinstance(model, (CLIPModel, MetaClip2Model)):
            tokens: torch.Tensor = _final_norm(model)(
                model.vision_model(**pixels, output_hidden_states=True).hidden_states[-1]
            )
            expected: torch.Tensor = model.visual_projection(tokens[:, 1:].mean(dim=1))
        else:
            assert isinstance(model, (SiglipModel, Siglip2Model))
            # An attention whose query is zero scores every patch alike.
            attention: torch.nn.Module = model.get_submodule("vision_model.head.attention")
            assert isinstance(attention, torch.nn.MultiheadAttention)
            attention.get_parameter("in_proj_weight")[: attention.embed_dim] = 0.0
            attention.get_parameter("in_proj_bias")[: attention.embed_dim] = 0.0
            expected = _pooler_output(cast(Callable[..., object], model.get_image_features), pixels)
    assert_close(embedding, expected, 1e-5)


@pytest.mark.parametrize(
    "pooling", [p for p in GlobalPooling if p not in (GlobalPooling.HEAD, GlobalPooling.CLASS_TOKEN)]
)
def test_naflex_pools_only_the_patches_of_each_image(pooling: GlobalPooling, tmp_path: Path) -> None:
    extraction: FeatureExtraction = FeatureExtraction(
        layers=(1,), global_pooling=pooling, layer_global_pooling=pooling, is_local_included=False
    )
    settings: EncoderSettings = tiny_settings(TinyArchitecture.SIGLIP_2_NAFLEX, tmp_path, extraction)
    images: list[Image.Image] = random_images(*IMAGE_SIZES)
    together: ImageFeatures[Float32Array] = settings.build().encode_images(images)
    model: PreTrainedModel = tiny_model(TinyArchitecture.SIGLIP_2_NAFLEX).eval()
    assert isinstance(model, Siglip2Model)
    pixels: dict[str, torch.Tensor] = _pixels(TinyArchitecture.SIGLIP_2_NAFLEX)
    with torch.inference_mode():
        states: tuple[torch.Tensor, ...] = model.vision_model(**pixels, output_hidden_states=True).hidden_states
        layers: list[torch.Tensor] = [model.vision_model.post_layernorm(states[layer]) for layer in (-1, 1)]
    counts: list[int] = [int(count) for count in pixels["pixel_attention_mask"].sum(dim=1)]
    assert min(counts) < 16
    for tokens, pooled in zip(layers, [together.global_feature, together.layer(1).global_feature], strict=True):
        for row, count in enumerate(counts):
            patches: torch.Tensor = tokens[row, :count]
            match pooling:
                case GlobalPooling.MEAN:
                    expected: torch.Tensor = patches.mean(dim=0)
                case GlobalPooling.MAX:
                    expected = patches.amax(dim=0)
                case GlobalPooling.GENERALIZED_MEAN:
                    expected = patches.clamp(min=1e-6).pow(3.0).mean(dim=0).pow(1 / 3)
                case GlobalPooling.HEAD | GlobalPooling.CLASS_TOKEN:
                    raise AssertionError
            assert_close(pooled[row], expected, 1e-5)


def test_naflex_has_no_local_features(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.SIGLIP_2_NAFLEX, tmp_path, FeatureExtraction())
    with pytest.raises(ValueError, match="is_local_included"):
        settings.build()
