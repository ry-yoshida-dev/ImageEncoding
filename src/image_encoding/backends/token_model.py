from abc import abstractmethod
from collections.abc import Mapping
from typing import override

import torch

from .model import ImageModel
from .model_io import ImageModelInput, ImageModelOutput, LayerOutput


class TokenImageModel(ImageModel):
    """
    What every Vision Transformer shares: layers are token sequences, of which the class token is global, the patch
    tokens are local, and register tokens, which hold no location, are left out.

    The last layer is read after the final layer norm, applied to every token, so that local features share the scale
    of the class token. By default the head is that class token, and there is no joint image-text space.
    """

    def __init__(
        self,
        *,
        block_count: int,
        patch_size: int | list[int] | tuple[int, int],
        leading_token_count: int,
        is_layer_normalized: bool,
    ) -> None:
        """
        Parameters
        ----------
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
        super().__init__()
        self._block_count: int = block_count
        self._patch_shape: tuple[int, int] = (
            (patch_size, patch_size) if isinstance(patch_size, int) else (patch_size[0], patch_size[1])
        )
        self._leading_token_count: int = leading_token_count
        self._is_layer_normalized: bool = is_layer_normalized

    @property
    @override
    def layer_count(self) -> int:
        return self._block_count + 1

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

    def _head(self, tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """
        Global features of the normalized last layer, shape (B, D); the class token unless a backend pools otherwise.
        """
        return tokens[:, 0]

    def _embedding(self, tokens: torch.Tensor, mask: torch.Tensor | None, head: torch.Tensor) -> torch.Tensor | None:
        """
        Image embeddings in the joint image-text space, shape (B, E), from the normalized last layer or its head; None
        without such a space.
        """
        return None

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
    def forward(self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]) -> ImageModelOutput:
        tokens, states = self._layer_tokens(inputs, layers)
        grid_shape: tuple[int, int] = self._grid_shape(inputs)
        mask: torch.Tensor | None = self._patch_mask(inputs)
        head: torch.Tensor = self._head(tokens, mask)
        return ImageModelOutput(
            last=self._layer(tokens, grid_shape, mask),
            layers=tuple(
                self._layer(self._final_norm(state) if self._is_layer_normalized else state, grid_shape, mask)
                for state in states
            ),
            head=head,
            embedding=self._embedding(tokens, mask, head),
        )

    def _layer(self, tokens: torch.Tensor, grid_shape: tuple[int, int], mask: torch.Tensor | None) -> LayerOutput:
        # Patch tokens are stored row by row.
        patches: torch.Tensor = tokens[:, self._leading_token_count :]
        return LayerOutput(
            class_token=tokens[:, 0] if self._leading_token_count > 0 else None,
            grid=patches.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], *grid_shape),
            mask=None if mask is None else mask.reshape(tokens.shape[0], *grid_shape).bool(),
        )
