from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

import torch
from array_type import Float32Array

from .image import ImageFeatures
from .layers import LayerFeatures
from .model_tensor import ModelTensor
from .tensor_kind import TensorKind


@dataclass(frozen=True, eq=False)
class JointImageFeatures[ArrayT: (Float32Array, torch.Tensor)](ImageFeatures[ArrayT]):
    """
    Features of images by a joint image-text model, CLIP or SigLIP, which embeds them into the space of texts too.

    Attributes
    ----------
    joint_embedding : ArrayT
        Image embeddings in the joint image-text space, shape (B, E), which ``embedding`` returns.
    """

    joint_embedding: ArrayT

    @property
    @override
    def embedding(self) -> ArrayT:
        return self.joint_embedding

    @override
    def _image_tensors(self) -> dict[ModelTensor, ArrayT]:
        return {ModelTensor(TensorKind.EMBEDDING): self.joint_embedding}

    @override
    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[ModelTensor, ValueT],
        last_type: type[LayerFeatures[torch.Tensor]],
        layer_types: Mapping[int, type[LayerFeatures[torch.Tensor]]],
    ) -> "JointImageFeatures[ValueT]":
        features: ImageFeatures[ValueT] = ImageFeatures.from_model_tensors(values, last_type, layer_types)
        return JointImageFeatures(
            last=features.last,
            layers=features.layers,
            joint_embedding=values[ModelTensor(TensorKind.EMBEDDING)],
        )
