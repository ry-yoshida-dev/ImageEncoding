from dataclasses import dataclass
from typing import ClassVar, override

from model_downloader import ModelCatalog
from transformers import ConvNextModel, ConvNextV2Model, ResNetModel

from ...pretrained.transformers import TransformersCheckpoint
from ..loaded_models import LoadedModels
from ..transformers_parameters import TransformersParameters
from .architecture import ConvolutionalArchitecture
from .model import ConvolutionalImageModel
from .weights import CONVOLUTIONAL_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class ConvolutionalParameters(TransformersParameters):
    """
    Parameters of ResNet, ConvNeXt and ConvNeXt V2 checkpoints; the checkpoint itself names its architecture.
    """

    WEIGHTS: ClassVar[ModelCatalog] = CONVOLUTIONAL_WEIGHTS
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @override
    def _load(self, checkpoint: TransformersCheckpoint) -> LoadedModels:
        model: ResNetModel | ConvNextModel | ConvNextV2Model
        match checkpoint.architecture(ConvolutionalArchitecture):
            case ConvolutionalArchitecture.RESNET:
                model = checkpoint.loader.load_model(ResNetModel)
            case ConvolutionalArchitecture.CONVNEXT:
                model = checkpoint.loader.load_model(ConvNextModel)
            case ConvolutionalArchitecture.CONVNEXT_V2:
                model = checkpoint.loader.load_model(ConvNextV2Model)
        return LoadedModels(
            image_model=ConvolutionalImageModel(model),
            image_processor=checkpoint.loader.load_image_processor(),
            text_model=None,
            use_assessment=checkpoint.use_assessment,
        )
