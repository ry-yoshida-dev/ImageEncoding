from dataclasses import dataclass
from typing import ClassVar, override

from license_kit import UseAssessment
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import Dinov2Model, Dinov2WithRegistersModel, DINOv3ViTModel

from ....features import FeatureLayout, GlobalPooling, ModelFamily
from ...loaded_models import LoadedModels
from ...transformers_parameters import TransformersParameters
from .architecture import DinoArchitecture
from .model import DinoImageModel
from .weights import DINO_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class DinoParameters(TransformersParameters):
    """
    Parameters of DINOv2 and DINOv3 checkpoints; the checkpoint itself names its architecture.

    Attributes
    ----------
    is_layer_normalized : bool
        Whether the final layer norm is applied to the requested intermediate layers too, as DINOv2 does.
    """

    WEIGHTS: ClassVar[ModelCatalog] = DINO_WEIGHTS
    FAMILY: ClassVar[ModelFamily] = ModelFamily.VISION_TRANSFORMER
    HEAD_POOLING: ClassVar[GlobalPooling] = GlobalPooling.CLASS_TOKEN
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    is_layer_normalized: bool = True

    @override
    def _load(
        self, loader: TransformersLoader, use_assessment: UseAssessment | None, layout: FeatureLayout
    ) -> LoadedModels:
        return LoadedModels(
            image_model=self._image_model(loader, layout),
            image_processor=loader.load_image_processor(),
            text_model=None,
            use_assessment=use_assessment,
        )

    def _image_model(self, loader: TransformersLoader, layout: FeatureLayout) -> DinoImageModel:
        match self._architecture(loader, DinoArchitecture):
            case DinoArchitecture.DINOV2:
                dinov2: Dinov2Model = loader.load_model(Dinov2Model)
                return DinoImageModel(
                    dinov2, dinov2.layernorm, layout, register_count=0, is_layer_normalized=self.is_layer_normalized
                )
            case DinoArchitecture.DINOV2_WITH_REGISTERS:
                registers: Dinov2WithRegistersModel = loader.load_model(Dinov2WithRegistersModel)
                return DinoImageModel(
                    registers,
                    registers.layernorm,
                    layout,
                    register_count=int(registers.config.num_register_tokens),
                    is_layer_normalized=self.is_layer_normalized,
                )
            case DinoArchitecture.DINOV3:
                dinov3: DINOv3ViTModel = loader.load_model(DINOv3ViTModel)
                return DinoImageModel(
                    dinov3,
                    dinov3.norm,
                    layout,
                    register_count=int(dinov3.config.num_register_tokens),
                    is_layer_normalized=self.is_layer_normalized,
                )
