from typing import ClassVar, override

import torch
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import (
    BaseImageProcessor,
    CLIPImageProcessor,
    CLIPModel,
    CLIPVisionConfig,
    MetaClip2Model,
    MetaClip2VisionConfig,
)

from ....loading import ImageModel, TextModel, TransformersCheckpointLoader
from ....results import ClassTokenFeatures, LayerFeatures, TensorLayout
from .model import ClipImageModel
from .text_model import ClipTextModel
from .weights import CLIP_WEIGHTS


class ClipCheckpointLoader(TransformersCheckpointLoader):
    """
    Loads CLIP and MetaCLIP 2; the checkpoint itself names its architecture.

    A checkpoint without ``preprocessor_config.json``, as most conversions of DFN CLIP are, is given the preprocessing
    of OpenAI's CLIP at the resolution of its vision model.
    """

    WEIGHTS: ClassVar[ModelCatalog] = CLIP_WEIGHTS
    MODELS: ClassVar[tuple[type[CLIPModel | MetaClip2Model], ...]] = (
        CLIPModel,
        MetaClip2Model,
    )
    LAYER_TYPE: ClassVar[type[LayerFeatures[torch.Tensor]]] = ClassTokenFeatures
    IS_EMBEDDING_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = True

    @classmethod
    @override
    def _load(
        cls, loader: TransformersLoader, layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        model: CLIPModel | MetaClip2Model = cls._load_model(loader, cls.MODELS)
        return (
            ClipImageModel(model, layout),
            loader.load_image_processor()
            if loader.is_image_processor_included
            else cls._default_image_processor(model.vision_model.config),
            ClipTextModel(model, loader.load_tokenizer()),
        )

    @staticmethod
    def _default_image_processor(config: CLIPVisionConfig | MetaClip2VisionConfig) -> BaseImageProcessor:
        if not isinstance(config.image_size, int):
            raise ValueError(f"the vision model must state the side of its square images. got {config.image_size}")
        return CLIPImageProcessor(
            size={"shortest_edge": config.image_size},
            crop_size={"height": config.image_size, "width": config.image_size},
        )
