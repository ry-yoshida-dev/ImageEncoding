from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, override

import torch
from array_type import Float32Array

from .base import LayerFeatures


@dataclass(frozen=True, eq=False)
class PatchTokenFeatures[ArrayT: (Float32Array, torch.Tensor)](LayerFeatures[ArrayT]):
    """
    A layer of a Vision Transformer: patch tokens, whose average is the global feature for want of a class token, as in
    SigLIP. Register tokens, which hold no location, are left out.

    Attributes
    ----------
    patch_tokens : ArrayT
        Patch tokens, row by row of the grid, shape (B, N, D).
    grid_shape : tuple[int, int]
        Rows and columns of the patch grid, whose product is N.
    mask : ArrayT | None
        One for a patch and zero for padding, which the average leaves out, shape (B, N); None when images are not
        padded. It stays in the model, so features read back from model tensors have none.
    """

    TENSOR_NAMES: ClassVar[tuple[str, ...]] = ("patch_tokens",)

    patch_tokens: ArrayT
    grid_shape: tuple[int, int]
    mask: ArrayT | None = field(default=None, kw_only=True)

    @property
    @override
    def global_feature(self) -> ArrayT:
        if self.mask is None:
            return self.patch_tokens.mean(1)
        weights: ArrayT = self.mask[:, :, None]
        total: ArrayT = (self.patch_tokens * weights).sum(1)
        patch_count: ArrayT = weights.sum(1)
        return total / patch_count

    @property
    @override
    def local_feature(self) -> ArrayT:
        return self.patch_tokens

    @property
    @override
    def local_feature_map(self) -> ArrayT:
        batch_size, _, width = self.patch_tokens.shape
        return self.patch_tokens.swapaxes(1, 2).reshape(batch_size, width, *self.grid_shape)

    @override
    def to_model_tensors(self) -> tuple[ArrayT, ...]:
        return (self._patch_grid(),)

    def _patch_grid(self) -> ArrayT:
        # Shape (B, h, w, D), so that every runtime tells the grid.
        batch_size, _, width = self.patch_tokens.shape
        return self.patch_tokens.reshape(batch_size, *self.grid_shape, width)

    @override
    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        tensors: Sequence[ValueT],
    ) -> "PatchTokenFeatures[ValueT]":
        grid: ValueT = tensors[0]
        batch_size, rows, columns, width = grid.shape
        return PatchTokenFeatures(grid.reshape(batch_size, rows * columns, width), (rows, columns))
