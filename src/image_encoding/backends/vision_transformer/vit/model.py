from transformers import ViTModel

from ....features import FeatureLayout
from ..transformers_model import TransformersImageModel


class VitImageModel(TransformersImageModel):
    """
    ViT, whose head is the class token after the final layer norm.

    This replaces the ``tanh`` pooler of ``ViTModel``, which classification checkpoints do not train.
    """

    def __init__(self, model: ViTModel, layout: FeatureLayout, *, is_layer_normalized: bool) -> None:
        """
        Parameters
        ----------
        model : ViTModel
            Loaded Vision Transformer.
        layout : FeatureLayout
            Features to return.
        is_layer_normalized : bool
            Whether the final layer norm is applied to the requested layers too.
        """
        super().__init__(
            model,
            model.layernorm,
            layout,
            block_count=int(model.config.num_hidden_layers),
            patch_size=model.config.patch_size,
            leading_token_count=1,
            is_layer_normalized=is_layer_normalized,
        )
