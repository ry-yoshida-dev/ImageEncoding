from collections.abc import Mapping
from typing import ClassVar, override

import torch
from model_downloader import ModelCatalog
from PIL.Image import Resampling
from transformers import BaseImageProcessor, ViTImageProcessor
from transformers.utils.constants import IMAGENET_STANDARD_MEAN, IMAGENET_STANDARD_STD

from ....loading import ImageModel, StateDictCheckpointLoader, TextModel
from ....results import ClassTokenFeatures, LayerFeatures, TensorLayout
from .model import ClipReidImageModel
from .weights import CLIP_REID_WEIGHTS


class ClipReidCheckpointLoader(StateDictCheckpointLoader):
    """
    Loads CLIP-ReID with a Vision Transformer.

    Person crops are resized to 256x128 without keeping their aspect ratio and scaled to ``[-1, 1]``, as the authors
    test.
    """

    WEIGHTS: ClassVar[ModelCatalog] = CLIP_REID_WEIGHTS
    LAYER_TYPE: ClassVar[type[LayerFeatures[torch.Tensor]]] = ClassTokenFeatures
    IS_EMBEDDING_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @classmethod
    @override
    def _load(
        cls, state: Mapping[str, torch.Tensor], layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        return (
            ClipReidImageModel.from_state(state, layout),
            ViTImageProcessor(
                size={"height": 256, "width": 128},
                resample=Resampling.BILINEAR,
                image_mean=IMAGENET_STANDARD_MEAN,
                image_std=IMAGENET_STANDARD_STD,
            ),
            None,
        )
