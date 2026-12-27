from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from license_kit import UseAssessment
from model_downloader import ModelCatalog
from PIL.Image import Resampling
from transformers import ViTImageProcessor
from transformers.utils.constants import IMAGENET_STANDARD_MEAN, IMAGENET_STANDARD_STD

from ....features import FeatureLayout, GlobalPooling, ModelFamily
from ...loaded_models import LoadedModels
from ...state_dict_parameters import StateDictParameters
from .model import ClipReidImageModel
from .weights import CLIP_REID_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class ClipReidParameters(StateDictParameters):
    """
    Parameters of CLIP-ReID with a Vision Transformer.

    Person crops are resized to 256x128 without keeping their aspect ratio and scaled to ``[-1, 1]``, as the authors
    test. ``weights`` of the settings is a name of catalog weights or a local ``.pth`` file.

    Attributes
    ----------
    is_layer_normalized : bool
        Whether the final layer norm is applied to the requested intermediate layers too.
    """

    WEIGHTS: ClassVar[ModelCatalog] = CLIP_REID_WEIGHTS
    FAMILY: ClassVar[ModelFamily] = ModelFamily.VISION_TRANSFORMER
    HEAD_POOLING: ClassVar[GlobalPooling] = GlobalPooling.HEAD
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    is_layer_normalized: bool = True

    @override
    def _load(
        self, state: Mapping[str, torch.Tensor], use_assessment: UseAssessment | None, layout: FeatureLayout
    ) -> LoadedModels:
        return LoadedModels(
            image_model=ClipReidImageModel.from_state(state, layout, self.is_layer_normalized),
            image_processor=ViTImageProcessor(
                size={"height": 256, "width": 128},
                resample=Resampling.BILINEAR,
                image_mean=IMAGENET_STANDARD_MEAN,
                image_std=IMAGENET_STANDARD_STD,
            ),
            text_model=None,
            use_assessment=use_assessment,
        )
