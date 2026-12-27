from collections.abc import Mapping
from typing import ClassVar, override

import torch
from model_downloader import ModelCatalog
from PIL.Image import Resampling
from transformers import BaseImageProcessor, ViTImageProcessor
from transformers.utils.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from ....loading import ImageModel, StateDictCheckpointLoader, TextModel
from ....results import CnnFeatures, LayerFeatures, TensorLayout
from .model import OsnetAinImageModel
from .weights import OSNET_AIN_WEIGHTS


class OsnetAinCheckpointLoader(StateDictCheckpointLoader):
    """
    Loads OSNet-AIN x1.0, whose network and preprocessing are fixed.

    Person crops are resized to 256x128 without keeping their aspect ratio and normalized with the ImageNet mean and
    deviation, as Torchreid tests.
    """

    WEIGHTS: ClassVar[ModelCatalog] = OSNET_AIN_WEIGHTS
    LAYER_TYPE: ClassVar[type[LayerFeatures[torch.Tensor]]] = CnnFeatures
    IS_EMBEDDING_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @classmethod
    @override
    def _load(
        cls, state: Mapping[str, torch.Tensor], layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        return (
            OsnetAinImageModel.from_state(state, layout),
            ViTImageProcessor(
                size={"height": 256, "width": 128},
                resample=Resampling.BILINEAR,
                image_mean=IMAGENET_DEFAULT_MEAN,
                image_std=IMAGENET_DEFAULT_STD,
            ),
            None,
        )
