from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from .patch_token import PatchTokenFeatures


@dataclass(frozen=True, eq=False)
class ClassTokenFeatures[ArrayT: (Float32Array, torch.Tensor)](PatchTokenFeatures[ArrayT]):
    """
    A layer of a Vision Transformer whose class token is the global feature.

    Attributes
    ----------
    class_token : ArrayT
        Class token, shape (B, D).
    """

    TENSOR_NAMES: ClassVar[tuple[str, ...]] = ("patch_tokens", "class_token")

    class_token: ArrayT

    @property
    @override
    def global_feature(self) -> ArrayT:
        return self.class_token

    @override
    def to_model_tensors(self) -> tuple[ArrayT, ...]:
        return self._patch_grid(), self.class_token

    @override
    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        tensors: Sequence[ValueT],
    ) -> "ClassTokenFeatures[ValueT]":
        patches: PatchTokenFeatures[ValueT] = PatchTokenFeatures.from_model_tensors(tensors)
        return ClassTokenFeatures(patches.patch_tokens, patches.grid_shape, class_token=tensors[1])
