from typing import ClassVar, override

import torch
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import BaseImageProcessor, Dinov2Model, Dinov2WithRegistersModel, DINOv3ViTModel

from ....loading import ImageModel, TextModel, TransformersCheckpointLoader
from ....results import ClassTokenFeatures, LayerFeatures, TensorLayout
from .model import DinoImageModel
from .weights import DINO_WEIGHTS


class DinoCheckpointLoader(TransformersCheckpointLoader):
    """
    Loads DINOv2 and DINOv3; the checkpoint itself names its architecture.
    """

    WEIGHTS: ClassVar[ModelCatalog] = DINO_WEIGHTS
    MODELS: ClassVar[tuple[type[Dinov2Model | Dinov2WithRegistersModel | DINOv3ViTModel], ...]] = (
        Dinov2Model,
        Dinov2WithRegistersModel,
        DINOv3ViTModel,
    )
    LAYER_TYPE: ClassVar[type[LayerFeatures[torch.Tensor]]] = ClassTokenFeatures
    IS_EMBEDDING_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @classmethod
    @override
    def _load(
        cls, loader: TransformersLoader, layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        model: Dinov2Model | Dinov2WithRegistersModel | DINOv3ViTModel = cls._load_model(loader, cls.MODELS)
        return (
            DinoImageModel(model, layout),
            loader.load_image_processor(),
            None,
        )
