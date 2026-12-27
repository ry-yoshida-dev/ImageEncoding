from typing import override

import torch
from transformers import Siglip2Model, SiglipModel

from ....results import TensorLayout
from ..transformers_model import TransformersImageModel
from .uniform_attention_pooling import UniformAttentionPooling


class SiglipImageModel(TransformersImageModel):
    """
    The image side of SigLIP: a Vision Transformer without a class token, whose head pools the patch tokens by attention
    straight into the joint space.
    """

    def __init__(
        self,
        model: SiglipModel | Siglip2Model,
        layout: TensorLayout,
    ) -> None:
        """
        Parameters
        ----------
        model : SiglipModel | Siglip2Model
            Loaded dual encoder.
        layout : TensorLayout
            Features to return.

        Raises
        ------
        ValueError
            If the vision model has no attention pooling head.
        """
        if not model.vision_model.use_head:
            raise ValueError("the SigLIP vision model has no attention pooling head to embed images with.")
        super().__init__(
            model.vision_model,
            model.vision_model.post_layernorm,
            layout,
            block_count=int(model.vision_model.config.num_hidden_layers),
            patch_size=model.vision_model.config.patch_size,
            leading_token_count=0,
        )
        # The head runs in _embedding, so the vision model need not run it too.
        model.vision_model.use_head = False
        self._pooling_head: torch.nn.Module = model.vision_model.head
        self._uniform_pooling: UniformAttentionPooling = UniformAttentionPooling(model.vision_model.head)
        self._is_patch_mean: bool = layout.settings.is_patch_mean_embedded

    @override
    def _embedding(self, tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if self._is_patch_mean:
            averaged: torch.Tensor = self._uniform_pooling(tokens, mask)
            return averaged
        attended: torch.Tensor = self._pooling_head(tokens) if mask is None else self._pooling_head(tokens, mask)
        return attended
