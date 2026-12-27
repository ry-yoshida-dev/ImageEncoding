from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from ..kind import FeatureKind
from .base import LayerFeatures


@dataclass(frozen=True, eq=False)
class GlobalOnlyFeatures[ArrayT: (Float32Array, torch.Tensor)](LayerFeatures[ArrayT]):
    """
    A layer of any model whose local features the settings leave out, so that only the vector leaves the model.

    Attributes
    ----------
    pooled : ArrayT
        Global features, shape (B, D).
    """

    KINDS: ClassVar[tuple[FeatureKind, ...]] = (FeatureKind.GLOBAL_FEATURE,)

    pooled: ArrayT

    @property
    @override
    def global_feature(self) -> ArrayT:
        return self.pooled

    @property
    @override
    def local_feature(self) -> ArrayT:
        raise ValueError("local features were left out; set features.is_local_included to true.")

    @property
    @override
    def local_feature_map(self) -> ArrayT:
        return self.local_feature

    @override
    def to_outputs(self) -> dict[FeatureKind, ArrayT]:
        return {FeatureKind.GLOBAL_FEATURE: self.pooled}

    @override
    @staticmethod
    def from_outputs[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[FeatureKind, ValueT],
    ) -> "GlobalOnlyFeatures[ValueT]":
        return GlobalOnlyFeatures(values[FeatureKind.GLOBAL_FEATURE])
