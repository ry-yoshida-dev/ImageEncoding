from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

import numpy as np
import torch
from array_type import Float32Array


class LayerFeatures[ArrayT: (Float32Array, torch.Tensor)](ABC):
    """
    Features of one layer for a batch of images, one row per image, as NumPy arrays or as tensors on a device.

    Each type holds the arrays its family of models yields; ``global_feature`` and ``local_feature`` read them by their
    meaning, whatever the family.

    Attributes
    ----------
    TENSOR_NAMES : tuple[str, ...]
        Model tensors the type is made of, in the order of the model.
    """

    TENSOR_NAMES: ClassVar[tuple[str, ...]]

    @property
    @abstractmethod
    def global_feature(self) -> ArrayT:
        """
        One vector per image.

        Returns
        -------
        ArrayT
            Global features, shape (B, D).
        """

    @property
    def l2_normalized_global_feature(self) -> ArrayT:
        """
        One vector of length 1 per image, as for cosine similarity search.

        Returns
        -------
        ArrayT
            Global features scaled to unit length, shape (B, D).
        """
        vectors: ArrayT = self.global_feature
        # The lower bound of the lengths keeps a zero vector zero.
        if isinstance(vectors, torch.Tensor):
            return torch.nn.functional.normalize(vectors, dim=-1, eps=1e-12)
        lengths: Float32Array = np.linalg.norm(vectors, axis=-1, keepdims=True).astype(np.float32)
        scaled: Float32Array = (vectors / np.maximum(lengths, 1e-12)).astype(np.float32)
        return scaled

    @property
    @abstractmethod
    def local_feature(self) -> ArrayT:
        """
        Features of each location, in the shape of the family.

        Returns
        -------
        ArrayT
            Feature map of a CNN, shape (B, C, h, w), or patch tokens of a Vision Transformer, row by row of the grid,
            shape (B, N, D).

        Raises
        ------
        ValueError
            If the settings leave local features out.
        """

    @property
    @abstractmethod
    def local_feature_map(self) -> ArrayT:
        """
        Features of each location on the image grid, in one shape for every family.

        Returns
        -------
        ArrayT
            Local features, channel first, shape (B, D, h, w).

        Raises
        ------
        ValueError
            If the settings leave local features out.
        """

    @abstractmethod
    def to_model_tensors(self) -> tuple[ArrayT, ...]:
        """
        Return the arrays as the model returned them.

        Returns
        -------
        tuple[ArrayT, ...]
            Array of each of ``TENSOR_NAMES``.
        """

    @staticmethod
    @abstractmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        tensors: Sequence[ValueT],
    ) -> "LayerFeatures[ValueT]":
        """
        Arrange the tensors of a model for one layer.

        Parameters
        ----------
        tensors : Sequence[ValueT]
            Array of each of ``TENSOR_NAMES``.

        Returns
        -------
        LayerFeatures[ValueT]
            Features holding the arrays.
        """
