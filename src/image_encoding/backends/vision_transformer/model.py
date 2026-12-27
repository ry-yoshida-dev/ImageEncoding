import torch
from transformers import Dinov2Model, Dinov2WithRegistersModel, DINOv3ViTModel, ViTModel

from ..transformers_model import TransformersImageModel


class VisionTransformerImageModel(TransformersImageModel):
    """
    ViT, DINOv2 or DINOv3, whose head is the class token after the final layer norm, as DINOv2 and DINOv3 pool.

    For ViT this replaces the ``tanh`` pooler of ``ViTModel``, which classification checkpoints do not train.
    """

    def __init__(
        self,
        model: ViTModel | Dinov2Model | Dinov2WithRegistersModel | DINOv3ViTModel,
        final_norm: torch.nn.Module,
        register_count: int,
        is_layer_normalized: bool,
    ) -> None:
        """
        Parameters
        ----------
        model : ViTModel | Dinov2Model | Dinov2WithRegistersModel | DINOv3ViTModel
            Loaded Vision Transformer.
        final_norm : torch.nn.Module
            The layer norm ``model`` applies after its last block.
        register_count : int
            Register tokens between the class token and the patch tokens.
        is_layer_normalized : bool
            Whether the final layer norm is applied to the requested layers too.
        """
        super().__init__(
            model,
            final_norm,
            block_count=int(model.config.num_hidden_layers),
            patch_size=model.config.patch_size,
            leading_token_count=1 + register_count,
            is_layer_normalized=is_layer_normalized,
        )
