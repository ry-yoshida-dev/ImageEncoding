from abc import abstractmethod
from typing import override

import torch

from ...loading import ImageModel
from ...results import ClassTokenFeatures, ImageFeatures, PatchTokenFeatures, TensorLayout


class TokenImageModel(ImageModel):
    """
    What every Vision Transformer shares: layers are token sequences, of which the class token is global, the patch
    tokens are local, and register tokens, which hold no location, are left out.

    The last layer is read after the final layer norm, applied to every token, so that local features share the scale
    of the class token. By default no embedding is made.
    """

    def __init__(
        self,
        layout: TensorLayout,
        *,
        block_count: int,
        patch_size: int | list[int] | tuple[int, int],
        leading_token_count: int,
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
        """
        super().__init__(layout, layer_count=block_count + 1)
        self._patch_shape: tuple[int, int] = (
            (patch_size, patch_size) if isinstance(patch_size, int) else (patch_size[0], patch_size[1])
        )
        self._leading_token_count: int = leading_token_count
        self._is_layer_normalized: bool = layout.settings.is_layer_normalized

    @abstractmethod
    def _layer_tokens(
        self, layers: tuple[int, ...], **inputs: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """
        Tokens of the last layer after the final layer norm, and those of the requested layers before it, each of shape
        (B, T, D), of a network taking ``inputs``. Layers that are not requested are not kept, since those of one batch
        may take gigabytes.
        """

    @abstractmethod
    def _final_norm(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Apply the layer norm the model applies after its last block.
        """

    def _embedding(self, tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor | None:
        """
        Vectors the model makes from the normalized last layer, shape (B, E); None unless a backend makes them.
        """
        return None

    @override
    def _run(self, pixel_values: torch.Tensor, layers: tuple[int, ...]) -> ImageFeatures[torch.Tensor]:
        tokens, states = self._layer_tokens(layers, pixel_values=pixel_values)
        height, width = pixel_values.shape[-2:]
        grid_shape: tuple[int, int] = height // self._patch_shape[0], width // self._patch_shape[1]
        return self._features(tokens, dict(zip(layers, states, strict=True)), grid_shape, None)

    def _features(
        self,
        tokens: torch.Tensor,
        states: dict[int, torch.Tensor],
        grid_shape: tuple[int, int],
        mask: torch.Tensor | None,
    ) -> ImageFeatures[torch.Tensor]:
        """
        Features of the tokens of the last layer and of the requested layers by index, whose patches lie on a grid of
        ``grid_shape``. ``mask`` is one for a patch and zero for padding, shape (B, N); None without padding.
        """
        embedding: torch.Tensor | None = self._embedding(tokens, mask)
        return ImageFeatures(
            last=self._layer(tokens, grid_shape, mask),
            layers={
                layer: self._layer(self._final_norm(state) if self._is_layer_normalized else state, grid_shape, mask)
                for layer, state in states.items()
            },
            embedding=None if embedding is None else embedding.float(),
        )

    def _layer(
        self, tokens: torch.Tensor, grid_shape: tuple[int, int], mask: torch.Tensor | None
    ) -> PatchTokenFeatures[torch.Tensor]:
        patch_tokens: torch.Tensor = tokens[:, self._leading_token_count :].float()
        weights: torch.Tensor | None = None if mask is None else mask.bool().float()
        if self._leading_token_count == 0:
            return PatchTokenFeatures(patch_tokens, grid_shape, mask=weights)
        return ClassTokenFeatures(patch_tokens, grid_shape, tokens[:, 0].float(), mask=weights)
