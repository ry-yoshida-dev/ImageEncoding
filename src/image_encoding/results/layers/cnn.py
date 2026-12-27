from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from .base import LayerFeatures


@dataclass(frozen=True, eq=False)
class CnnFeatures[ArrayT: (Float32Array, torch.Tensor)](LayerFeatures[ArrayT]):
    """
    A layer of a CNN: a feature map, whose average over the grid is the global feature.

    Attributes
    ----------
    feature_map : ArrayT
        Output of the stem or of a stage, shape (B, C, h, w).
    """

    TENSOR_NAMES: ClassVar[tuple[str, ...]] = ("feature_map",)

    feature_map: ArrayT

    @property
    @override
    def global_feature(self) -> ArrayT:
        return self.feature_map.mean((2, 3))

    @property
    @override
    def local_feature(self) -> ArrayT:
        return self.feature_map

    @property
    @override
    def local_feature_map(self) -> ArrayT:
        return self.feature_map

    @override
    def to_model_tensors(self) -> tuple[ArrayT, ...]:
        return (self.feature_map,)

    @override
    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        tensors: Sequence[ValueT],
    ) -> "CnnFeatures[ValueT]":
        return CnnFeatures(tensors[0])
