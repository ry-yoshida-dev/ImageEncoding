from typing import override

import torch
from transformers.modeling_outputs import BaseModelOutput

from ...results import TensorLayout
from .token_model import TokenImageModel


class TransformersImageModel(TokenImageModel):
    """
    A Vision Transformer of Hugging Face ``transformers``, which returns its hidden states, the last after its final
    layer norm.
    """

    def __init__(
        self,
        vision_model: torch.nn.Module,
        final_norm: torch.nn.Module,
        layout: TensorLayout,
        *,
        block_count: int,
        patch_size: int | list[int] | tuple[int, int],
        leading_token_count: int,
    ) -> None:
        """
        Parameters
        ----------
        vision_model : torch.nn.Module
            Loaded Vision Transformer.
        final_norm : torch.nn.Module
            The layer norm ``vision_model`` applies after its last block.
        layout : TensorLayout
            Features to return.
        block_count : int
            Number of transformer blocks.
        patch_size : int | list[int] | tuple[int, int]
            Side of a square patch in pixels, or its height and width.
        leading_token_count : int
            Tokens before the patch tokens, as in ``TokenImageModel``.
        """
        super().__init__(
            layout,
            block_count=block_count,
            patch_size=patch_size,
            leading_token_count=leading_token_count,
        )
        self._vision_model: torch.nn.Module = vision_model
        self._norm: torch.nn.Module = final_norm

    @override
    def _layer_tokens(
        self, layers: tuple[int, ...], **inputs: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        # Given indices, transformers 5.24 and later keep those states only, with None in the place of the others.
        # Earlier versions take the list for true and keep them all, at the same positions.
        output: BaseModelOutput = self._vision_model(**inputs, output_hidden_states=list(layers) or False)
        if output.last_hidden_state is None:
            raise RuntimeError("the vision model returned no last hidden state.")
        states: tuple[torch.Tensor, ...] = output.hidden_states or ()
        return output.last_hidden_state, tuple(states[layer] for layer in layers)

    @override
    def _final_norm(self, tokens: torch.Tensor) -> torch.Tensor:
        normalized: torch.Tensor = self._norm(tokens)
        return normalized
