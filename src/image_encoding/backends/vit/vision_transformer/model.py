from transformers import ViTModel

from ....results import TensorLayout
from ..transformers_model import TransformersImageModel


class VitImageModel(TransformersImageModel):
    """
    ViT, whose global feature is the class token after the final layer norm.

    This replaces the ``tanh`` pooler of ``ViTModel``, which classification checkpoints do not train.
    """

    def __init__(self, model: ViTModel, layout: TensorLayout) -> None:
        """
        Parameters
        ----------
        model : ViTModel
            Loaded Vision Transformer.
        layout : TensorLayout
            Features to return.
        """
        super().__init__(
            model,
            model.layernorm,
            layout,
            block_count=int(model.config.num_hidden_layers),
            patch_size=model.config.patch_size,
            leading_token_count=1,
        )
