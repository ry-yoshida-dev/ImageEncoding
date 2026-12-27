from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from ..tensor_kind import TensorKind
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

    KINDS: ClassVar[tuple[TensorKind, ...]] = (TensorKind.GLOBAL_FEATURE,)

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
    def to_model_tensors(self) -> dict[TensorKind, ArrayT]:
        return {TensorKind.GLOBAL_FEATURE: self.pooled}

    @override
    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[TensorKind, ValueT],
    ) -> "GlobalOnlyFeatures[ValueT]":
        return GlobalOnlyFeatures(values[TensorKind.GLOBAL_FEATURE])
