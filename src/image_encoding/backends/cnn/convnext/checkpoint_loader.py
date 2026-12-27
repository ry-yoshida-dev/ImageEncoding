from typing import ClassVar, override

import torch
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import BaseImageProcessor, ConvNextModel, ConvNextV2Model

from ....loading import ImageModel, TextModel, TransformersCheckpointLoader
from ....results import CnnFeatures, LayerFeatures, TensorLayout
from ..transformers_model import TransformersFeatureMapModel
from .weights import CONVNEXT_WEIGHTS


class ConvnextCheckpointLoader(TransformersCheckpointLoader):
    """
    Loads ConvNeXt and ConvNeXt V2; the checkpoint itself names its architecture.
    """

    WEIGHTS: ClassVar[ModelCatalog] = CONVNEXT_WEIGHTS
    MODELS: ClassVar[tuple[type[ConvNextModel | ConvNextV2Model], ...]] = (
        ConvNextModel,
        ConvNextV2Model,
    )
    LAYER_TYPE: ClassVar[type[LayerFeatures[torch.Tensor]]] = CnnFeatures
    IS_EMBEDDING_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @classmethod
    @override
    def _load(
        cls, loader: TransformersLoader, layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        model: ConvNextModel | ConvNextV2Model = cls._load_model(loader, cls.MODELS)
        return (
            TransformersFeatureMapModel(model, layout),
            loader.load_image_processor(),
            None,
        )
