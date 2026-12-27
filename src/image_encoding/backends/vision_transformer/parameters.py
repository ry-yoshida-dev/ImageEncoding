from dataclasses import dataclass
from typing import ClassVar, override

from model_downloader import ModelCatalog
from transformers import Dinov2Model, Dinov2WithRegistersModel, DINOv3ViTModel, ViTModel

from ...pretrained.transformers import TransformersCheckpoint
from ..loaded_models import LoadedModels
from ..transformers_parameters import TransformersParameters
from .architecture import VisionTransformerArchitecture
from .model import VisionTransformerImageModel
from .weights import VISION_TRANSFORMER_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class VisionTransformerParameters(TransformersParameters):
    """
    Parameters of ViT, DINOv2 and DINOv3 checkpoints; the checkpoint itself names its architecture.

    Attributes
    ----------
    is_layer_normalized : bool
        Whether the final layer norm is applied to the requested intermediate layers too, as DINOv2 does.
    """

    WEIGHTS: ClassVar[ModelCatalog] = VISION_TRANSFORMER_WEIGHTS
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    is_layer_normalized: bool = True

    @override
    def _load(self, checkpoint: TransformersCheckpoint) -> LoadedModels:
        return LoadedModels(
            image_model=self._image_model(checkpoint),
            image_processor=checkpoint.loader.load_image_processor(),
            text_model=None,
            use_assessment=checkpoint.use_assessment,
        )

    def _image_model(self, checkpoint: TransformersCheckpoint) -> VisionTransformerImageModel:
        match checkpoint.architecture(VisionTransformerArchitecture):
            case VisionTransformerArchitecture.VIT:
                # Classification checkpoints do not train the tanh pooler, so it is not built.
                vit: ViTModel = checkpoint.loader.load_model(ViTModel, add_pooling_layer=False)
                return VisionTransformerImageModel(vit, vit.layernorm, 0, self.is_layer_normalized)
            case VisionTransformerArchitecture.DINOV2:
                dinov2: Dinov2Model = checkpoint.loader.load_model(Dinov2Model)
                return VisionTransformerImageModel(dinov2, dinov2.layernorm, 0, self.is_layer_normalized)
            case VisionTransformerArchitecture.DINOV2_WITH_REGISTERS:
                registers: Dinov2WithRegistersModel = checkpoint.loader.load_model(Dinov2WithRegistersModel)
                return VisionTransformerImageModel(
                    registers, registers.layernorm, int(registers.config.num_register_tokens), self.is_layer_normalized
                )
            case VisionTransformerArchitecture.DINOV3:
                dinov3: DINOv3ViTModel = checkpoint.loader.load_model(DINOv3ViTModel)
                return VisionTransformerImageModel(
                    dinov3, dinov3.norm, int(dinov3.config.num_register_tokens), self.is_layer_normalized
                )
