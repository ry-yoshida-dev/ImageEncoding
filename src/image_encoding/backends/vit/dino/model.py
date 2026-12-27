from transformers import Dinov2Model, Dinov2WithRegistersModel, DINOv3ViTModel

from ....results import TensorLayout
from ..transformers_model import TransformersImageModel


class DinoImageModel(TransformersImageModel):
    """
    DINOv2 or DINOv3, whose global feature is the class token after the final layer norm, as both pool.
    """

    def __init__(
        self,
        model: Dinov2Model | Dinov2WithRegistersModel | DINOv3ViTModel,
        layout: TensorLayout,
    ) -> None:
        """
        Parameters
        ----------
        model : Dinov2Model | Dinov2WithRegistersModel | DINOv3ViTModel
            Loaded Vision Transformer.
        layout : TensorLayout
            Features to return.
        """
        register_count: int = 0 if isinstance(model, Dinov2Model) else int(model.config.num_register_tokens)
        super().__init__(
            model,
            model.norm if isinstance(model, DINOv3ViTModel) else model.layernorm,
            layout,
            block_count=int(model.config.num_hidden_layers),
            patch_size=model.config.patch_size,
            leading_token_count=1 + register_count,
        )
