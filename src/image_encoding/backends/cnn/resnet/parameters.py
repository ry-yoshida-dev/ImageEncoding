from dataclasses import dataclass
from typing import ClassVar, override

from license_kit import UseAssessment
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import ResNetModel

from ....features import FeatureLayout, GlobalPooling, ModelFamily
from ...loaded_models import LoadedModels
from ...transformers_parameters import TransformersParameters
from ..transformers_model import TransformersFeatureMapModel
from .architecture import ResnetArchitecture
from .weights import RESNET_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class ResnetParameters(TransformersParameters):
    """
    Parameters of ResNet checkpoints.
    """

    WEIGHTS: ClassVar[ModelCatalog] = RESNET_WEIGHTS
    FAMILY: ClassVar[ModelFamily] = ModelFamily.CNN
    HEAD_POOLING: ClassVar[GlobalPooling] = GlobalPooling.MEAN
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @override
    def _load(
        self, loader: TransformersLoader, use_assessment: UseAssessment | None, layout: FeatureLayout
    ) -> LoadedModels:
        match self._architecture(loader, ResnetArchitecture):
            case ResnetArchitecture.RESNET:
                model: ResNetModel = loader.load_model(ResNetModel)
        return LoadedModels(
            image_model=TransformersFeatureMapModel(model, layout),
            image_processor=loader.load_image_processor(),
            text_model=None,
            use_assessment=use_assessment,
        )
