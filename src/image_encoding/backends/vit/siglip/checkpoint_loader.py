from typing import ClassVar, override

import torch
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import BaseImageProcessor, Siglip2Model, SiglipModel

from ....loading import ImageModel, TextModel, TransformersCheckpointLoader
from ....results import LayerFeatures, PatchTokenFeatures, TensorLayout
from .model import SiglipImageModel
from .naflex_model import NaflexImageModel
from .text_model import SiglipTextModel
from .weights import SIGLIP_WEIGHTS


class SiglipCheckpointLoader(TransformersCheckpointLoader):
    """
    Loads SigLIP and SigLIP 2; the checkpoint itself names its architecture.

    NaFlex checkpoints return no local features, since every image has its own patch grid, and cannot be exported.
    """

    WEIGHTS: ClassVar[ModelCatalog] = SIGLIP_WEIGHTS
    MODELS: ClassVar[tuple[type[SiglipModel | Siglip2Model], ...]] = (
        SiglipModel,
        Siglip2Model,
    )
    LAYER_TYPE: ClassVar[type[LayerFeatures[torch.Tensor]]] = PatchTokenFeatures
    IS_EMBEDDING_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = True

    @classmethod
    @override
    def _load(
        cls, loader: TransformersLoader, layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        model: SiglipModel | Siglip2Model = cls._load_model(loader, cls.MODELS)
        # SigLIP 2 at one input size is published as a SiglipModel; Siglip2Model is NaFlex only.
        image_model: SiglipImageModel = (
            NaflexImageModel(model, layout) if isinstance(model, Siglip2Model) else SiglipImageModel(model, layout)
        )
        return (
            image_model,
            loader.load_image_processor(),
            SiglipTextModel(model, loader.load_tokenizer()),
        )
