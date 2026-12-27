from dataclasses import dataclass
from typing import ClassVar, override

from license_kit import UseAssessment
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import ViTModel

from ....features import ModelFamily, TensorLayout
from ...loaded_models import LoadedModels
from ...transformers_parameters import TransformersParameters
from .architecture import VitArchitecture
from .model import VitImageModel
from .weights import VIT_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class VitParameters(TransformersParameters):
    """
    Parameters of ViT checkpoints.

    Attributes
    ----------
    is_layer_normalized : bool
        Whether the final layer norm is applied to the requested intermediate layers too.
    """

    WEIGHTS: ClassVar[ModelCatalog] = VIT_WEIGHTS
    FAMILY: ClassVar[ModelFamily] = ModelFamily.VISION_TRANSFORMER
    IS_HEAD_INCLUDED: ClassVar[bool] = False
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    is_layer_normalized: bool = True

    @override
    def _load(
        self, loader: TransformersLoader, use_assessment: UseAssessment | None, layout: TensorLayout
    ) -> LoadedModels:
        match self._architecture(loader, VitArchitecture):
            case VitArchitecture.VIT:
                # Classification checkpoints do not train the tanh pooler, so it is not built.
                model: ViTModel = loader.load_model(ViTModel, add_pooling_layer=False)
        return LoadedModels(
            image_model=VitImageModel(model, layout, is_layer_normalized=self.is_layer_normalized),
            image_processor=loader.load_image_processor(),
            text_model=None,
            use_assessment=use_assessment,
        )
