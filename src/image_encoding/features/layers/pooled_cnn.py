from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from ..kind import FeatureKind
from .cnn import CnnFeatures


@dataclass(frozen=True, eq=False)
class PooledCnnFeatures[ArrayT: (Float32Array, torch.Tensor)](CnnFeatures[ArrayT]):
    """
    A layer of a CNN whose global feature is not the plain average: the head of ConvNeXt or OSNet, another pooling the
    settings choose, or a vector scaled to unit length.

    Attributes
    ----------
    pooled : ArrayT
        Vector the model pooled, shape (B, D); D may differ from the channels of the feature map.
    """

    KINDS: ClassVar[tuple[FeatureKind, ...]] = (FeatureKind.GLOBAL_FEATURE, FeatureKind.FEATURE_MAP)

    pooled: ArrayT

    @property
    @override
    def global_feature(self) -> ArrayT:
        return self.pooled

    @override
    def to_outputs(self) -> dict[FeatureKind, ArrayT]:
        return {FeatureKind.GLOBAL_FEATURE: self.pooled, FeatureKind.FEATURE_MAP: self.feature_map}

    @override
    @staticmethod
    def from_outputs[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[FeatureKind, ValueT],
    ) -> "PooledCnnFeatures[ValueT]":
        return PooledCnnFeatures(feature_map=values[FeatureKind.FEATURE_MAP], pooled=values[FeatureKind.GLOBAL_FEATURE])
