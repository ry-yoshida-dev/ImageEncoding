from collections.abc import Mapping
from typing import override

import torch
from transformers.modeling_outputs import BaseModelOutput

from ...features import FeatureLayout
from ...model_interfaces.image import ImageModelInput
from .token_model import TokenImageModel


class TransformersImageModel(TokenImageModel):
    """
    A Vision Transformer of Hugging Face ``transformers``, which takes ``INPUTS`` by name and returns its hidden states,
    the last after its final layer norm.
    """

    def __init__(
        self,
        vision_model: torch.nn.Module,
        final_norm: torch.nn.Module,
        layout: FeatureLayout,
        *,
        block_count: int,
        patch_size: int | list[int] | tuple[int, int],
        leading_token_count: int,
        is_layer_normalized: bool,
    ) -> None:
        """
        Parameters
        ----------
        vision_model : torch.nn.Module
            Loaded Vision Transformer.
        final_norm : torch.nn.Module
            The layer norm ``vision_model`` applies after its last block.
        layout : FeatureLayout
            Features to return.
        block_count : int
            Number of transformer blocks.
        patch_size : int | list[int] | tuple[int, int]
            Side of a square patch in pixels, or its height and width.
        leading_token_count : int
            Tokens before the patch tokens, as in ``TokenImageModel``.
        is_layer_normalized : bool
            Whether the final layer norm is applied to the requested layers too.
        """
        super().__init__(
            layout,
            block_count=block_count,
            patch_size=patch_size,
            leading_token_count=leading_token_count,
            is_layer_normalized=is_layer_normalized,
        )
        self._vision_model: torch.nn.Module = vision_model
        self._norm: torch.nn.Module = final_norm

    @override
    def _layer_tokens(
        self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        output: BaseModelOutput = self._vision_model(
            **{name.value: inputs[name] for name in self.INPUTS}, output_hidden_states=bool(layers)
        )
        if output.last_hidden_state is None:
            raise RuntimeError("the vision model returned no last hidden state.")
        states: tuple[torch.Tensor, ...] = output.hidden_states or ()
        return output.last_hidden_state, tuple(states[layer] for layer in layers)

    @override
    def _final_norm(self, tokens: torch.Tensor) -> torch.Tensor:
        normalized: torch.Tensor = self._norm(tokens)
        return normalized
