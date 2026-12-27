from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from license_kit import UseAssessment
from model_downloader import ModelCatalog
from PIL.Image import Resampling
from transformers import ViTImageProcessor
from transformers.utils.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from ....features import FeatureLayout, GlobalPooling, ModelFamily
from ...loaded_models import LoadedModels
from ...state_dict_parameters import StateDictParameters
from .model import OsnetAinImageModel
from .weights import OSNET_AIN_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class OsnetAinParameters(StateDictParameters):
    """
    Parameters of OSNet-AIN x1.0: none, since the network and its preprocessing are fixed.

    Person crops are resized to 256x128 without keeping their aspect ratio and normalized with the ImageNet mean and
    deviation, as Torchreid tests. ``weights`` of the settings is a name of catalog weights or a local ``.pth`` file.
    """

    WEIGHTS: ClassVar[ModelCatalog] = OSNET_AIN_WEIGHTS
    FAMILY: ClassVar[ModelFamily] = ModelFamily.CNN
    HEAD_POOLING: ClassVar[GlobalPooling] = GlobalPooling.HEAD
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @override
    def _load(
        self, state: Mapping[str, torch.Tensor], use_assessment: UseAssessment | None, layout: FeatureLayout
    ) -> LoadedModels:
        return LoadedModels(
            image_model=OsnetAinImageModel.from_state(state, layout),
            image_processor=ViTImageProcessor(
                size={"height": 256, "width": 128},
                resample=Resampling.BILINEAR,
                image_mean=IMAGENET_DEFAULT_MEAN,
                image_std=IMAGENET_DEFAULT_STD,
            ),
            text_model=None,
            use_assessment=use_assessment,
        )
