from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from ..kind import FeatureKind
from .vision_transformer import VisionTransformerFeatures


@dataclass(frozen=True, eq=False)
class ClassTokenFeatures[ArrayT: (Float32Array, torch.Tensor)](VisionTransformerFeatures[ArrayT]):
    """
    A layer of a Vision Transformer whose class token is the global feature.

    Attributes
    ----------
    class_token : ArrayT
        Class token, shape (B, D).
    """

    KINDS: ClassVar[tuple[FeatureKind, ...]] = (FeatureKind.CLASS_TOKEN, FeatureKind.PATCH_TOKENS)

    class_token: ArrayT

    @property
    @override
    def global_feature(self) -> ArrayT:
        return self.class_token

    @override
    def to_outputs(self) -> dict[FeatureKind, ArrayT]:
        return {FeatureKind.CLASS_TOKEN: self.class_token, FeatureKind.PATCH_TOKENS: self._patch_grid()}

    @override
    @staticmethod
    def from_outputs[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[FeatureKind, ValueT],
    ) -> "ClassTokenFeatures[ValueT]":
        patch_tokens, grid_shape = VisionTransformerFeatures._split_grid(values[FeatureKind.PATCH_TOKENS])
        return ClassTokenFeatures(patch_tokens, grid_shape, class_token=values[FeatureKind.CLASS_TOKEN])
