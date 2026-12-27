from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, override

import torch
from array_type import Float32Array

from ..tensor_kind import TensorKind
from .vision_transformer import VisionTransformerFeatures


@dataclass(frozen=True, eq=False)
class PooledTokenFeatures[ArrayT: (Float32Array, torch.Tensor)](VisionTransformerFeatures[ArrayT]):
    """
    A layer of a Vision Transformer whose global feature is not the plain class token: the attention pooling of SigLIP,
    whose other layers average their patch tokens for want of a class token, the vector of CLIP-ReID, or a vector scaled
    to unit length.

    Attributes
    ----------
    pooled : ArrayT
        Vector the model pooled, shape (B, D); D may differ from the size of a token.
    """

    KINDS: ClassVar[tuple[TensorKind, ...]] = (TensorKind.GLOBAL_FEATURE, TensorKind.PATCH_TOKENS)

    pooled: ArrayT

    @property
    @override
    def global_feature(self) -> ArrayT:
        return self.pooled

    @override
    def to_model_tensors(self) -> dict[TensorKind, ArrayT]:
        return {TensorKind.GLOBAL_FEATURE: self.pooled, TensorKind.PATCH_TOKENS: self._patch_grid()}

    @override
    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[TensorKind, ValueT],
    ) -> "PooledTokenFeatures[ValueT]":
        patch_tokens, grid_shape = VisionTransformerFeatures._split_grid(values[TensorKind.PATCH_TOKENS])
        return PooledTokenFeatures(patch_tokens, grid_shape, pooled=values[TensorKind.GLOBAL_FEATURE])
