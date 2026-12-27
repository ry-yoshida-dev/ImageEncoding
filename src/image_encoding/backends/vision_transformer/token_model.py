from abc import abstractmethod
from collections.abc import Mapping
from typing import override

import torch

from ...features import TensorKind, TensorLayout
from ...model_interfaces.image import ImageModel, ImageModelInput, LayersAndHeads
from .class_token_layer import ClassTokenLayer
from .token_layer import TokenLayer


class TokenImageModel(ImageModel):
    """
    What every Vision Transformer shares: layers are token sequences, of which the class token is global, the patch
    tokens are local, and register tokens, which hold no location, are left out.

    The last layer is read after the final layer norm, applied to every token, so that local features share the scale
    of the class token. By default the head is that class token, so the model adds no vector of its own.
    """

    def __init__(
        self,
        layout: TensorLayout,
        *,
        block_count: int,
        patch_size: int | list[int] | tuple[int, int],
        leading_token_count: int,
        is_layer_normalized: bool,
    ) -> None:
        """
        Parameters
        ----------
        layout : TensorLayout
            Features to return.
        block_count : int
            Number of transformer blocks.
        patch_size : int | list[int] | tuple[int, int]
            Side of a square patch in pixels, or its height and width.
        leading_token_count : int
            Tokens before the patch tokens: the class token, then register tokens; ``0`` for models without a class
            token.
        is_layer_normalized : bool
            Whether the final layer norm is applied to the requested layers too.
        """
        super().__init__(layout, layer_count=block_count + 1)
        self._patch_shape: tuple[int, int] = (
            (patch_size, patch_size) if isinstance(patch_size, int) else (patch_size[0], patch_size[1])
        )
        self._leading_token_count: int = leading_token_count
        self._is_layer_normalized: bool = is_layer_normalized

    @abstractmethod
    def _layer_tokens(
        self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """
        Tokens of the last layer after the final layer norm, and those of the requested layers before it, each of shape
        (B, T, D). Layers that are not requested are not kept, since those of one batch may take gigabytes.
        """

    @abstractmethod
    def _final_norm(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Apply the layer norm the model applies after its last block.
        """

    def _heads(self, tokens: torch.Tensor, mask: torch.Tensor | None) -> dict[TensorKind, torch.Tensor]:
        """
        Vectors the model pools itself from the normalized last layer, as in ``LayersAndHeads.heads``; none unless a
        backend pools its own.
        """
        return {}

    def _patch_mask(self, inputs: Mapping[ImageModelInput, torch.Tensor]) -> torch.Tensor | None:
        """
        One for each patch token and zero for padding, shape (B, N); None when images are not padded.
        """
        return None

    def _grid_shape(self, inputs: Mapping[ImageModelInput, torch.Tensor]) -> tuple[int, int]:
        """
        Rows and columns the patch tokens are laid out in.
        """
        pixel_values: torch.Tensor = inputs[ImageModelInput.PIXEL_VALUES]
        return pixel_values.shape[-2] // self._patch_shape[0], pixel_values.shape[-1] // self._patch_shape[1]

    @override
    def _run(self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]) -> LayersAndHeads:
        tokens, states = self._layer_tokens(inputs, layers)
        grid_shape: tuple[int, int] = self._grid_shape(inputs)
        mask: torch.Tensor | None = self._patch_mask(inputs)
        return LayersAndHeads(
            last=self._layer(tokens, grid_shape, mask),
            layers=tuple(
                self._layer(self._final_norm(state) if self._is_layer_normalized else state, grid_shape, mask)
                for state in states
            ),
            heads=self._heads(tokens, mask),
        )

    def _layer(self, tokens: torch.Tensor, grid_shape: tuple[int, int], mask: torch.Tensor | None) -> TokenLayer:
        patch_tokens: torch.Tensor = tokens[:, self._leading_token_count :]
        padding: torch.Tensor | None = None if mask is None else mask.bool()
        if self._leading_token_count == 0:
            return TokenLayer(patch_tokens, grid_shape, padding)
        return ClassTokenLayer(patch_tokens, grid_shape, padding, class_token=tokens[:, 0])
