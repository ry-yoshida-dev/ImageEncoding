from dataclasses import dataclass
from typing import ClassVar, override

from license_kit import UseAssessment
from model_downloader import ModelCatalog
from model_loader.transformers import TransformersLoader
from transformers import (
    BaseImageProcessor,
    CLIPImageProcessor,
    CLIPModel,
    CLIPVisionConfig,
    MetaClip2Model,
    MetaClip2VisionConfig,
)

from ....features import FeatureLayout, GlobalPooling, ModelFamily
from ...loaded_models import LoadedModels
from ...transformers_parameters import TransformersParameters
from .architecture import ClipArchitecture
from .embedding_pooling import ClipEmbeddingPooling
from .model import ClipImageModel
from .text_model import ClipTextModel
from .weights import CLIP_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class ClipParameters(TransformersParameters):
    """
    Parameters of CLIP and MetaCLIP 2 checkpoints; the checkpoint itself names its architecture.

    A checkpoint without ``preprocessor_config.json``, as most conversions of DFN CLIP are, is given the preprocessing
    of OpenAI's CLIP at the resolution of its vision model.

    Attributes
    ----------
    is_layer_normalized : bool
        Whether the final layer norm is applied to the requested intermediate layers too.
    embedding_pooling : ClipEmbeddingPooling
        Tokens the image embedding is projected from; the global feature stays the class token.
    """

    WEIGHTS: ClassVar[ModelCatalog] = CLIP_WEIGHTS
    FAMILY: ClassVar[ModelFamily] = ModelFamily.VISION_TRANSFORMER
    HEAD_POOLING: ClassVar[GlobalPooling] = GlobalPooling.CLASS_TOKEN
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = True

    is_layer_normalized: bool = True
    embedding_pooling: ClipEmbeddingPooling = ClipEmbeddingPooling.CLASS_TOKEN

    @override
    def _load(
        self, loader: TransformersLoader, use_assessment: UseAssessment | None, layout: FeatureLayout
    ) -> LoadedModels:
        model: CLIPModel | MetaClip2Model
        match self._architecture(loader, ClipArchitecture):
            case ClipArchitecture.CLIP:
                model = loader.load_model(CLIPModel)
            case ClipArchitecture.METACLIP_2:
                model = loader.load_model(MetaClip2Model)
        return LoadedModels(
            image_model=ClipImageModel(
                model, layout, is_layer_normalized=self.is_layer_normalized, embedding_pooling=self.embedding_pooling
            ),
            image_processor=loader.load_image_processor()
            if loader.is_image_processor_included
            else self._default_image_processor(model.vision_model.config),
            text_model=ClipTextModel(model, loader.load_tokenizer()),
            use_assessment=use_assessment,
        )

    @staticmethod
    def _default_image_processor(config: CLIPVisionConfig | MetaClip2VisionConfig) -> BaseImageProcessor:
        if not isinstance(config.image_size, int):
            raise ValueError(f"the vision model must state the side of its square images. got {config.image_size}")
        return CLIPImageProcessor(
            size={"shortest_edge": config.image_size},
            crop_size={"height": config.image_size, "width": config.image_size},
        )
