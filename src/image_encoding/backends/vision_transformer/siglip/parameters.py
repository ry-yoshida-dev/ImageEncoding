from dataclasses import dataclass
from typing import ClassVar, override

from license_kit import UseAssessment
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import Siglip2Model, SiglipModel

from ....features import FeatureLayout, GlobalPooling, ModelFamily
from ...loaded_models import LoadedModels
from ...transformers_parameters import TransformersParameters
from .architecture import SiglipArchitecture
from .embedding_pooling import SiglipEmbeddingPooling
from .model import SiglipImageModel
from .naflex_model import NaflexImageModel
from .text_model import SiglipTextModel
from .weights import SIGLIP_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class SiglipParameters(TransformersParameters):
    """
    Parameters of SigLIP and SigLIP 2 checkpoints; the checkpoint itself names its architecture.

    NaFlex checkpoints return no local features, since every image has its own patch grid, and cannot be exported.

    Attributes
    ----------
    is_layer_normalized : bool
        Whether the final layer norm is applied to the requested intermediate layers too.
    embedding_pooling : SiglipEmbeddingPooling
        How the image embedding is pooled from the patches; the global feature stays the attention pooling head.
    """

    WEIGHTS: ClassVar[ModelCatalog] = SIGLIP_WEIGHTS
    FAMILY: ClassVar[ModelFamily] = ModelFamily.VISION_TRANSFORMER
    HEAD_POOLING: ClassVar[GlobalPooling] = GlobalPooling.HEAD
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = True

    is_layer_normalized: bool = True
    embedding_pooling: SiglipEmbeddingPooling = SiglipEmbeddingPooling.ATTENTION

    @override
    def _load(
        self, loader: TransformersLoader, use_assessment: UseAssessment | None, layout: FeatureLayout
    ) -> LoadedModels:
        model: SiglipModel | Siglip2Model
        image_model_type: type[SiglipImageModel]
        match self._architecture(loader, SiglipArchitecture):
            case SiglipArchitecture.FIXED_RESOLUTION:
                model = loader.load_model(SiglipModel)
                image_model_type = SiglipImageModel
            case SiglipArchitecture.NAFLEX:
                model = loader.load_model(Siglip2Model)
                image_model_type = NaflexImageModel
        return LoadedModels(
            image_model=image_model_type(
                model, layout, is_layer_normalized=self.is_layer_normalized, embedding_pooling=self.embedding_pooling
            ),
            image_processor=loader.load_image_processor(),
            text_model=SiglipTextModel(model, loader.load_tokenizer()),
            use_assessment=use_assessment,
        )
