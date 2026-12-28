from pathlib import Path

import torch
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings
from tiny_architecture import TinyArchitecture
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    BaseImageProcessor,
    CLIPConfig,
    CLIPModel,
    ConvNextConfig,
    ConvNextModel,
    ConvNextV2Config,
    ConvNextV2Model,
    Dinov2Config,
    Dinov2Model,
    Dinov2WithRegistersConfig,
    Dinov2WithRegistersModel,
    DINOv3ViTConfig,
    DINOv3ViTModel,
    MetaClip2Config,
    MetaClip2Model,
    PreTrainedModel,
    PreTrainedTokenizerFast,
    ResNetConfig,
    ResNetModel,
    Siglip2Config,
    Siglip2ImageProcessor,
    Siglip2Model,
    SiglipConfig,
    SiglipModel,
    ViTConfig,
    ViTImageProcessor,
    ViTModel,
)

from image_encoding import EncoderSettings, FeatureSettings

IMAGE_SIZE: int = 32
PATCH_SIZE: int = 8
BLOCK_COUNT: int = 2
TOKEN_LIMIT: int = 16
VOCABULARY: tuple[str, ...] = ("[PAD]", "[UNK]", "a", "[EOS]", "photo", "of", "cat", "dog")
TEXT: dict[str, int] = {
    "hidden_size": 16,
    "num_hidden_layers": BLOCK_COUNT,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "vocab_size": 64,
    "max_position_embeddings": TOKEN_LIMIT,
    "eos_token_id": 3,
}
VISION: dict[str, int] = {
    "hidden_size": 16,
    "num_hidden_layers": BLOCK_COUNT,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "patch_size": PATCH_SIZE,
}


def tiny_model(architecture: TinyArchitecture) -> PreTrainedModel:
    """
    Build a model of random weights, the same at every call, small enough for unit tests.
    """
    torch.manual_seed(0)
    return _with_trained_norms(_initial_model(architecture))


def _initial_model(architecture: TinyArchitecture) -> PreTrainedModel:
    match architecture:
        case TinyArchitecture.RESNET:
            return ResNetModel(ResNetConfig(embedding_size=8, hidden_sizes=[8, 16], depths=[1, 1], layer_type="basic"))
        case TinyArchitecture.CONVNEXT:
            return ConvNextModel(ConvNextConfig(hidden_sizes=[8, 16], depths=[1, 1], num_stages=2))
        case TinyArchitecture.CONVNEXT_V2:
            return ConvNextV2Model(ConvNextV2Config(hidden_sizes=[8, 16], depths=[1, 1], num_stages=2))
        case TinyArchitecture.VIT:
            return ViTModel(
                ViTConfig(
                    hidden_size=16,
                    num_hidden_layers=BLOCK_COUNT,
                    num_attention_heads=2,
                    intermediate_size=32,
                    image_size=IMAGE_SIZE,
                    patch_size=PATCH_SIZE,
                ),
                add_pooling_layer=False,
            )
        case TinyArchitecture.DINOV2:
            return Dinov2Model(
                Dinov2Config(
                    image_size=IMAGE_SIZE,
                    patch_size=PATCH_SIZE,
                    mlp_ratio=2,
                    hidden_size=16,
                    num_hidden_layers=BLOCK_COUNT,
                    num_attention_heads=2,
                )
            )
        case TinyArchitecture.DINOV2_WITH_REGISTERS:
            return Dinov2WithRegistersModel(
                Dinov2WithRegistersConfig(
                    image_size=IMAGE_SIZE,
                    patch_size=PATCH_SIZE,
                    mlp_ratio=2,
                    num_register_tokens=architecture.register_count,
                    hidden_size=16,
                    num_hidden_layers=BLOCK_COUNT,
                    num_attention_heads=2,
                )
            )
        case TinyArchitecture.DINOV3:
            return DINOv3ViTModel(
                DINOv3ViTConfig(
                    num_register_tokens=architecture.register_count,
                    hidden_size=16,
                    num_hidden_layers=BLOCK_COUNT,
                    num_attention_heads=2,
                    intermediate_size=32,
                    image_size=IMAGE_SIZE,
                    patch_size=PATCH_SIZE,
                )
            )
        case TinyArchitecture.CLIP:
            return CLIPModel(
                CLIPConfig(text_config=TEXT, vision_config={**VISION, "image_size": IMAGE_SIZE}, projection_dim=8)
            )
        case TinyArchitecture.METACLIP_2:
            return MetaClip2Model(
                MetaClip2Config(text_config=TEXT, vision_config={**VISION, "image_size": IMAGE_SIZE}, projection_dim=8)
            )
        case TinyArchitecture.SIGLIP:
            return SiglipModel(SiglipConfig(text_config=TEXT, vision_config={**VISION, "image_size": IMAGE_SIZE}))
        case TinyArchitecture.SIGLIP_2_NAFLEX:
            return Siglip2Model(Siglip2Config(text_config=TEXT, vision_config={**VISION, "num_patches": 16}))


def tiny_image_processor(architecture: TinyArchitecture) -> BaseImageProcessor:
    """
    Build an image processor for the input size of the tiny models.
    """
    if architecture is TinyArchitecture.SIGLIP_2_NAFLEX:
        return Siglip2ImageProcessor(patch_size=PATCH_SIZE, max_num_patches=16)
    return ViTImageProcessor(size={"height": IMAGE_SIZE, "width": IMAGE_SIZE})


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    """
    Build a whitespace word-level tokenizer over ``VOCABULARY``, ending every text with the token CLIP pools.
    """
    tokenizer: Tokenizer = Tokenizer(
        WordLevel({token: index for index, token in enumerate(VOCABULARY)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(single="$A [EOS]", special_tokens=[("[EOS]", 3)])
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]")


def _with_trained_norms(model: PreTrainedModel) -> PreTrainedModel:
    """
    Give layer norms weights as training does. With the initial ones and zeros, a norm applied twice goes unnoticed.
    """
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            torch.nn.init.uniform_(module.weight, 0.5, 2.0)
            torch.nn.init.normal_(module.bias, std=0.5)
    return model


def save_checkpoint(architecture: TinyArchitecture, directory: Path) -> Path:
    """
    Save a tiny model with its image processor and, for joint image-text models, a tokenizer.
    """
    tiny_model(architecture).save_pretrained(directory)
    tiny_image_processor(architecture).save_pretrained(directory)
    if architecture.is_joint:
        tiny_tokenizer().save_pretrained(directory)
    return directory


def tiny_settings(
    architecture: TinyArchitecture,
    directory: Path,
    features: FeatureSettings | None = None,
) -> EncoderSettings:
    """
    Save a tiny checkpoint and describe it, with every layer and, where images share a grid, local features.
    """
    return EncoderSettings(
        backend=architecture.backend,
        weights=WeightsSettings(name=str(save_checkpoint(architecture, directory))),
        features=FeatureSettings(layers=(0, 1, -1), is_local_included=architecture.is_grid_shared)
        if features is None
        else features,
        execution=RuntimeSettings(device=Device.CPU, batch_size=2),
    )
