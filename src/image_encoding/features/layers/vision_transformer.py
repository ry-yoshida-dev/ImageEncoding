from dataclasses import dataclass
from typing import override

import torch
from array_type import Float32Array

from .base import LayerFeatures


@dataclass(frozen=True, eq=False)
class VisionTransformerFeatures[ArrayT: (Float32Array, torch.Tensor)](LayerFeatures[ArrayT]):
    """
    What every layer of a Vision Transformer holds: patch tokens. Register tokens, which hold no location, are left out.

    Attributes
    ----------
    patch_tokens : ArrayT
        Patch tokens, row by row of the grid, shape (B, N, D).
    grid_shape : tuple[int, int]
        Rows and columns of the patch grid, whose product is N.
    """

    patch_tokens: ArrayT
    grid_shape: tuple[int, int]

    @property
    @override
    def local_feature(self) -> ArrayT:
        return self.patch_tokens

    @property
    @override
    def local_feature_map(self) -> ArrayT:
        batch_size, _, width = self.patch_tokens.shape
        return self.patch_tokens.swapaxes(1, 2).reshape(batch_size, width, *self.grid_shape)

    def _patch_grid(self) -> ArrayT:
        batch_size, _, width = self.patch_tokens.shape
        return self.patch_tokens.reshape(batch_size, *self.grid_shape, width)

    @staticmethod
    def _split_grid[ValueT: (Float32Array, torch.Tensor)](grid: ValueT) -> tuple[ValueT, tuple[int, int]]:
        """
        Patch tokens of shape (B, N, D) and the shape of their grid, from tokens of shape (B, h, w, D).
        """
        batch_size, rows, columns, width = grid.shape
        return grid.reshape(batch_size, rows * columns, width), (rows, columns)
