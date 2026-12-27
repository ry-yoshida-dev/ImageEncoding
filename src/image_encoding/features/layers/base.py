from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar

import torch
from array_type import Float32Array

from ..kind import FeatureKind


class LayerFeatures[ArrayT: (Float32Array, torch.Tensor)](ABC):
    """
    Features of one layer for a batch of images, one row per image, as NumPy arrays or as tensors on a device.

    Each type holds the arrays its family of models yields; ``global_feature`` and ``local_feature`` read them by their
    meaning, whatever the family.

    Attributes
    ----------
    KINDS : tuple[FeatureKind, ...]
        Model outputs the type is made of, in output order.
    """

    KINDS: ClassVar[tuple[FeatureKind, ...]]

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
    def to_outputs(self) -> dict[FeatureKind, ArrayT]:
        """
        Return the arrays as the model returned them.

        Returns
        -------
        dict[FeatureKind, ArrayT]
            Array of each of ``KINDS``.
        """

    @staticmethod
    @abstractmethod
    def from_outputs[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[FeatureKind, ValueT],
    ) -> "LayerFeatures[ValueT]":
        """
        Arrange the outputs of a model for one layer.

        Parameters
        ----------
        values : Mapping[FeatureKind, ValueT]
            Array of each of ``KINDS``.

        Returns
        -------
        LayerFeatures[ValueT]
            Features holding the arrays.
        """
