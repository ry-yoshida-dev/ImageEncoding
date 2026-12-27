from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from ..tensor_kind import TensorKind
from .cnn import CnnFeatures


@dataclass(frozen=True, eq=False)
class PooledCnnFeatures[ArrayT: (Float32Array, torch.Tensor)](CnnFeatures[ArrayT]):
    """
    A layer of a CNN whose global feature is not the plain average: the head of ConvNeXt or OSNet, or a
    vector scaled to unit length.

    Attributes
    ----------
    pooled : ArrayT
        Vector the model pooled, shape (B, D); D may differ from the channels of the feature map.
    """

    KINDS: ClassVar[tuple[TensorKind, ...]] = (TensorKind.GLOBAL_FEATURE, TensorKind.FEATURE_MAP)

    pooled: ArrayT

    @property
    @override
    def global_feature(self) -> ArrayT:
        return self.pooled

    @override
    def to_model_tensors(self) -> dict[TensorKind, ArrayT]:
        return {TensorKind.GLOBAL_FEATURE: self.pooled, TensorKind.FEATURE_MAP: self.feature_map}

    @override
    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[TensorKind, ValueT],
    ) -> "PooledCnnFeatures[ValueT]":
        return PooledCnnFeatures(feature_map=values[TensorKind.FEATURE_MAP], pooled=values[TensorKind.GLOBAL_FEATURE])
