from collections.abc import Mapping
from typing import override

import torch
from transformers import CLIPModel, MetaClip2Model

from ....features import FeatureKind, FeatureLayout
from ....model_interfaces.image import ImageModelInput
from ..transformers_model import TransformersImageModel
from .embedding_pooling import ClipEmbeddingPooling


class ClipImageModel(TransformersImageModel):
    """
    The image side of CLIP: a Vision Transformer whose head is the class token, with a projection into the joint space.

    CLIP itself normalizes only the class token after the last block; here the same layer norm is applied to every
    token of the last layer, as in every Vision Transformer of this package.
    """

    def __init__(
        self,
        model: CLIPModel | MetaClip2Model,
        layout: FeatureLayout,
        *,
        is_layer_normalized: bool,
        embedding_pooling: ClipEmbeddingPooling,
    ) -> None:
        """
        Parameters
        ----------
        model : CLIPModel | MetaClip2Model
            Loaded dual encoder.
        layout : FeatureLayout
            Features to return.
        is_layer_normalized : bool
            Whether the final layer norm is applied to the requested layers too.
        embedding_pooling : ClipEmbeddingPooling
            Tokens projected into the joint space.
        """
        super().__init__(
            model.vision_model,
            model.vision_model.post_layernorm,
            layout,
            block_count=int(model.vision_model.config.num_hidden_layers),
            patch_size=model.vision_model.embeddings.patch_embedding.kernel_size[0],
            leading_token_count=1,
            is_layer_normalized=is_layer_normalized,
        )
        self._projection: torch.nn.Module = model.visual_projection
        self._embedding_pooling: ClipEmbeddingPooling = embedding_pooling

    @override
    def _layer_tokens(
        self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        tokens, states = super()._layer_tokens(inputs, layers)
        return self._final_norm(tokens), states

    @override
    def _heads(self, tokens: torch.Tensor, mask: torch.Tensor | None) -> dict[FeatureKind, torch.Tensor]:
        pooled: torch.Tensor
        match self._embedding_pooling:
            case ClipEmbeddingPooling.CLASS_TOKEN:
                pooled = tokens[:, 0]
            case ClipEmbeddingPooling.PATCH_MEAN:
                pooled = tokens[:, 1:].mean(dim=1)
        return {FeatureKind.EMBEDDING: self._projection(pooled)}
