from dataclasses import dataclass
from typing import ClassVar, override

from license_kit import UseAssessment
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import ConvNextModel, ConvNextV2Model

from ....features import FeatureLayout, GlobalPooling, ModelFamily
from ...loaded_models import LoadedModels
from ...transformers_parameters import TransformersParameters
from ..transformers_model import TransformersFeatureMapModel
from .architecture import ConvnextArchitecture
from .weights import CONVNEXT_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class ConvnextParameters(TransformersParameters):
    """
    Parameters of ConvNeXt and ConvNeXt V2 checkpoints; the checkpoint itself names its architecture.
    """

    WEIGHTS: ClassVar[ModelCatalog] = CONVNEXT_WEIGHTS
    FAMILY: ClassVar[ModelFamily] = ModelFamily.CNN
    HEAD_POOLING: ClassVar[GlobalPooling] = GlobalPooling.HEAD
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @override
    def _load(
        self, loader: TransformersLoader, use_assessment: UseAssessment | None, layout: FeatureLayout
    ) -> LoadedModels:
        model: ConvNextModel | ConvNextV2Model
        match self._architecture(loader, ConvnextArchitecture):
            case ConvnextArchitecture.CONVNEXT:
                model = loader.load_model(ConvNextModel)
            case ConvnextArchitecture.CONVNEXT_V2:
                model = loader.load_model(ConvNextV2Model)
        return LoadedModels(
            image_model=TransformersFeatureMapModel(model, layout),
            image_processor=loader.load_image_processor(),
            text_model=None,
            use_assessment=use_assessment,
        )
