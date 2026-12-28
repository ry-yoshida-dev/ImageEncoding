from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import pytest
import torch
from array_type import Float32Array
from assertions import assert_close
from model_downloader import ModelDownloader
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
from transformers.modeling_outputs import (
    BaseModelOutput,
    BaseModelOutputWithPooling,
    BaseModelOutputWithPoolingAndNoAttention,
)

from image_encoding import (
    ClassTokenFeatures,
    EncoderLoader,
    EncoderSettings,
    FeatureSettings,
    ImageEncoder,
    ImageFeatures,
)
from image_encoding.loading import ImageModel

IMAGE_SIZES: tuple[tuple[int, int], ...] = ((40, 30), (64, 20), (33, 90))
CNNS: tuple[TinyArchitecture, ...] = (
    TinyArchitecture.RESNET,
    TinyArchitecture.CONVNEXT,
    TinyArchitecture.CONVNEXT_V2,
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
    features: ImageFeatures[Float32Array] = EncoderLoader.load(tiny_settings(architecture, tmp_path)).encode_images(
        random_images(*IMAGE_SIZES)
    )
    model: PreTrainedModel = tiny_model(architecture).eval()
    assert isinstance(model, (ResNetModel, ConvNextModel, ConvNextV2Model))
    with torch.inference_mode():
        reference: BaseModelOutputWithPoolingAndNoAttention = model(**_pixels(architecture), output_hidden_states=True)
    assert reference.hidden_states is not None
    assert_close(features.global_feature, reference.hidden_states[-1].mean(dim=(2, 3)), 1e-5)
    assert_close(features.local_feature, reference.hidden_states[-1], 1e-5)
    for layer in (0, 1, -1):
        assert_close(features.layer(layer).local_feature, reference.hidden_states[layer], 1e-5)
        assert_close(features.layer(layer).global_feature, reference.hidden_states[layer].mean(dim=(2, 3)), 1e-5)


@pytest.mark.parametrize("is_layer_normalized", [True, False])
@pytest.mark.parametrize("architecture", SHARED_GRID_TRANSFORMERS)
def test_transformer_layers_split_into_class_token_and_grid(
    architecture: TinyArchitecture, is_layer_normalized: bool, tmp_path: Path
) -> None:
    is_class_token_included: bool = architecture.backend.checkpoint_loader.LAYER_TYPE is ClassTokenFeatures
    feature_settings: FeatureSettings = FeatureSettings(layers=(0, 1, -1), is_layer_normalized=is_layer_normalized)
    settings: EncoderSettings = tiny_settings(architecture, tmp_path, feature_settings)
    features: ImageFeatures[Float32Array] = EncoderLoader.load(settings).encode_images(random_images(*IMAGE_SIZES))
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
        [last, *requested],
        [features.local_feature_map, *(layer.local_feature_map for layer in features.layers.values())],
        strict=True,
    ):
        for row in range(side):
            for column in range(side):
                assert_close(local_feature[:, :, row, column], tokens[:, leading + row * side + column], 1e-5)
    for tokens, layer in zip(requested, features.layers.values(), strict=True):
        expected: torch.Tensor = tokens[:, 0] if is_class_token_included else tokens.mean(dim=1)
        assert_close(layer.global_feature, expected, 1e-5)
    if is_class_token_included:
        assert_close(features.last.global_feature, last[:, 0], 1e-5)


@pytest.mark.parametrize("architecture", [a for a in TinyArchitecture if a.is_joint])
def test_joint_embeddings_are_those_of_the_model(architecture: TinyArchitecture, tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(architecture, tmp_path))
    texts: list[str] = ["a photo of a cat", "dog"]
    embedding: Float32Array = encoder.encode_images(random_images(*IMAGE_SIZES)).global_feature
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
    settings: EncoderSettings = tiny_settings(
        architecture,
        tmp_path,
        FeatureSettings(is_local_included=False, is_patch_mean_embedded=True),
    )
    embedding: Float32Array = EncoderLoader.load(settings).encode_images(random_images(*IMAGE_SIZES)).global_feature
    model: PreTrainedModel = tiny_model(architecture).eval()
    pixels: dict[str, torch.Tensor] = _pixels(architecture)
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


def test_naflex_averages_only_the_patches_of_each_image(tmp_path: Path) -> None:
    feature_settings: FeatureSettings = FeatureSettings(layers=(0, 1), is_local_included=False)
    settings: EncoderSettings = tiny_settings(TinyArchitecture.SIGLIP_2_NAFLEX, tmp_path, feature_settings)
    images: list[Image.Image] = random_images(*IMAGE_SIZES)
    together: ImageFeatures[Float32Array] = EncoderLoader.load(settings).encode_images(images)
    model: PreTrainedModel = tiny_model(TinyArchitecture.SIGLIP_2_NAFLEX).eval()
    assert isinstance(model, Siglip2Model)
    pixels: dict[str, torch.Tensor] = _pixels(TinyArchitecture.SIGLIP_2_NAFLEX)
    with torch.inference_mode():
        states: tuple[torch.Tensor, ...] = model.vision_model(**pixels, output_hidden_states=True).hidden_states
        layers: list[torch.Tensor] = [model.vision_model.post_layernorm(states[layer]) for layer in (0, 1)]
    counts: list[int] = [int(count) for count in pixels["pixel_attention_mask"].sum(dim=1)]
    assert min(counts) < 16
    for tokens, pooled in zip(layers, [layer.global_feature for layer in together.layers.values()], strict=True):
        for row, count in enumerate(counts):
            assert_close(pooled[row], tokens[row, :count].mean(dim=0), 1e-5)


@pytest.mark.parametrize("architecture", [a for a in TinyArchitecture if a not in CNNS])
def test_only_requested_layers_are_kept(architecture: TinyArchitecture, tmp_path: Path) -> None:
    kept: list[int] = []

    def record(_: torch.nn.Module, __: object, output: BaseModelOutput) -> None:
        states: tuple[torch.Tensor | None, ...] = cast(tuple[torch.Tensor | None, ...], output.hidden_states)
        kept.extend(layer for layer, state in enumerate(states) if state is not None)

    settings: EncoderSettings = tiny_settings(
        architecture, tmp_path, FeatureSettings(layers=(1,), is_local_included=False)
    )
    model: ImageModel = settings.backend.checkpoint_loader.load(settings.weights, settings.features, ModelDownloader())[
        0
    ]
    model.get_submodule("_vision_model").register_forward_hook(record)
    with torch.inference_mode():
        model.eval()(**_pixels(architecture))
    assert kept == [1]


def test_naflex_has_no_local_features(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.SIGLIP_2_NAFLEX, tmp_path, FeatureSettings())
    with pytest.raises(ValueError, match="is_local_included"):
        EncoderLoader.load(settings)
