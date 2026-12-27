from typing import ClassVar, override

import torch
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import BaseImageProcessor, ResNetModel

from ....loading import ImageModel, TextModel, TransformersCheckpointLoader
from ....results import CnnFeatures, LayerFeatures, TensorLayout
from ..transformers_model import TransformersFeatureMapModel
from .weights import RESNET_WEIGHTS


class ResnetCheckpointLoader(TransformersCheckpointLoader):
    """
    Loads ResNet.
    """

    WEIGHTS: ClassVar[ModelCatalog] = RESNET_WEIGHTS
    MODELS: ClassVar[tuple[type[ResNetModel], ...]] = (ResNetModel,)
    LAYER_TYPE: ClassVar[type[LayerFeatures[torch.Tensor]]] = CnnFeatures
    IS_EMBEDDING_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @classmethod
    @override
    def _load(
        cls, loader: TransformersLoader, layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        model: ResNetModel = cls._load_model(loader, cls.MODELS)
        return (
            TransformersFeatureMapModel(model, layout),
            loader.load_image_processor(),
            None,
        )
