from typing import override

import torch
from transformers import CLIPModel, MetaClip2Model

from ....results import TensorLayout
from ..transformers_model import TransformersImageModel


class ClipImageModel(TransformersImageModel):
    """
    The image side of CLIP: a Vision Transformer whose class token is projected into the joint space.

    CLIP itself normalizes only the class token after the last block; here the same layer norm is applied to every
    token of the last layer, as in every Vision Transformer of this package.
    """

    def __init__(
        self,
        model: CLIPModel | MetaClip2Model,
        layout: TensorLayout,
    ) -> None:
        """
        Parameters
        ----------
        model : CLIPModel | MetaClip2Model
            Loaded dual encoder.
        layout : TensorLayout
            Features to return.
        """
        super().__init__(
            model.vision_model,
            model.vision_model.post_layernorm,
            layout,
            block_count=int(model.vision_model.config.num_hidden_layers),
            patch_size=model.vision_model.embeddings.patch_embedding.kernel_size[0],
            leading_token_count=1,
        )
        self._projection: torch.nn.Module = model.visual_projection
        self._is_patch_mean: bool = layout.settings.is_patch_mean_embedded

    @override
    def _layer_tokens(
        self, layers: tuple[int, ...], **inputs: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        tokens, states = super()._layer_tokens(layers, **inputs)
        return self._final_norm(tokens), states

    @override
    def _embedding(self, tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        pooled: torch.Tensor = tokens[:, 1:].mean(dim=1) if self._is_patch_mean else tokens[:, 0]
        embedding: torch.Tensor = self._projection(pooled)
        return embedding
