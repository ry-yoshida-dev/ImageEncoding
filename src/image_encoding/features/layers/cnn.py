from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from ..tensor_kind import TensorKind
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

    KINDS: ClassVar[tuple[TensorKind, ...]] = (TensorKind.FEATURE_MAP,)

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
    def to_model_tensors(self) -> dict[TensorKind, ArrayT]:
        return {TensorKind.FEATURE_MAP: self.feature_map}

    @override
    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[TensorKind, ValueT],
    ) -> "CnnFeatures[ValueT]":
        return CnnFeatures(values[TensorKind.FEATURE_MAP])
