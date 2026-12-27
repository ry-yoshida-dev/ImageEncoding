from typing import override

import torch
from transformers import Siglip2Model, SiglipModel

from ....features import FeatureKind, FeatureLayout
from ..transformers_model import TransformersImageModel
from .embedding_pooling import SiglipEmbeddingPooling
from .uniform_attention_pooling import UniformAttentionPooling


class SiglipImageModel(TransformersImageModel):
    """
    The image side of SigLIP: a Vision Transformer without a class token, whose head pools the patch tokens by attention
    straight into the joint space.
    """

    def __init__(
        self,
        model: SiglipModel | Siglip2Model,
        layout: FeatureLayout,
        *,
        is_layer_normalized: bool,
        embedding_pooling: SiglipEmbeddingPooling,
    ) -> None:
        """
        Parameters
        ----------
        model : SiglipModel | Siglip2Model
            Loaded dual encoder.
        layout : FeatureLayout
            Features to return.
        is_layer_normalized : bool
            Whether the final layer norm is applied to the requested layers too.
        embedding_pooling : SiglipEmbeddingPooling
            How the patch tokens are pooled into the joint space.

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
            is_layer_normalized=is_layer_normalized,
        )
        # The head runs in _heads, so the vision model need not run it too.
        model.vision_model.use_head = False
        self._pooling_head: torch.nn.Module = model.vision_model.head
        self._uniform_pooling: UniformAttentionPooling = UniformAttentionPooling(model.vision_model.head)
        self._embedding_pooling: SiglipEmbeddingPooling = embedding_pooling

    @override
    def _heads(self, tokens: torch.Tensor, mask: torch.Tensor | None) -> dict[FeatureKind, torch.Tensor]:
        pooled: torch.Tensor = self._pooling_head(tokens) if mask is None else self._pooling_head(tokens, mask)
        embedding: torch.Tensor
        match self._embedding_pooling:
            case SiglipEmbeddingPooling.ATTENTION:
                embedding = pooled
            case SiglipEmbeddingPooling.PATCH_MEAN:
                embedding = self._uniform_pooling(tokens, mask)
        return {FeatureKind.GLOBAL_FEATURE: pooled, FeatureKind.EMBEDDING: embedding}
