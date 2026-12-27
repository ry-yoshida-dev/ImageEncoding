from typing import ClassVar, override

import torch
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import BaseImageProcessor, ViTModel

from ....loading import ImageModel, TextModel, TransformersCheckpointLoader
from ....results import ClassTokenFeatures, LayerFeatures, TensorLayout
from .model import VitImageModel
from .weights import VIT_WEIGHTS


class VitCheckpointLoader(TransformersCheckpointLoader):
    """
    Loads ViT.
    """

    WEIGHTS: ClassVar[ModelCatalog] = VIT_WEIGHTS
    MODELS: ClassVar[tuple[type[ViTModel], ...]] = (ViTModel,)
    LAYER_TYPE: ClassVar[type[LayerFeatures[torch.Tensor]]] = ClassTokenFeatures
    IS_EMBEDDING_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @classmethod
    @override
    def _load(
        cls, loader: TransformersLoader, layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        # Classification checkpoints do not train the tanh pooler, so it is not built.
        model: ViTModel = cls._load_model(loader, cls.MODELS, add_pooling_layer=False)
        return (
            VitImageModel(model, layout),
            loader.load_image_processor(),
            None,
        )
