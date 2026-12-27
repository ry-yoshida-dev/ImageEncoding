from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from ..kind import FeatureKind
from .vision_transformer import VisionTransformerFeatures


@dataclass(frozen=True, eq=False)
class PooledTokenFeatures[ArrayT: (Float32Array, torch.Tensor)](VisionTransformerFeatures[ArrayT]):
    """
    A layer of a Vision Transformer whose global feature is not the plain class token: the attention pooling of SigLIP,
    which has no class token, the vector of CLIP-ReID, another pooling the settings choose, or a vector scaled to unit
    length.

    Attributes
    ----------
    pooled : ArrayT
        Vector the model pooled, shape (B, D); D may differ from the size of a token.
    """

    KINDS: ClassVar[tuple[FeatureKind, ...]] = (FeatureKind.GLOBAL_FEATURE, FeatureKind.PATCH_TOKENS)

    pooled: ArrayT

    @property
    @override
    def global_feature(self) -> ArrayT:
        return self.pooled

    @override
    def to_outputs(self) -> dict[FeatureKind, ArrayT]:
        return {FeatureKind.GLOBAL_FEATURE: self.pooled, FeatureKind.PATCH_TOKENS: self._patch_grid()}

    @override
    @staticmethod
    def from_outputs[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[FeatureKind, ValueT],
    ) -> "PooledTokenFeatures[ValueT]":
        patch_tokens, grid_shape = VisionTransformerFeatures._split_grid(values[FeatureKind.PATCH_TOKENS])
        return PooledTokenFeatures(patch_tokens, grid_shape, pooled=values[FeatureKind.GLOBAL_FEATURE])
