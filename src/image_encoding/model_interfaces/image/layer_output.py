from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar

import torch

from ...features import FeatureKind


class LayerOutput(ABC):
    """
    One layer of an image model, in the form of its family, which knows its arrays and how to pool them.

    Every pooled vector is float32.

    Attributes
    ----------
    GENERALIZED_MEAN_MINIMUM : float
        Value features are clamped to from below before the power of the generalized mean.
    """

    GENERALIZED_MEAN_MINIMUM: ClassVar[float] = 1e-6

    @abstractmethod
    def tensors(self) -> Mapping[FeatureKind, torch.Tensor]:
        """
        Arrays the layer holds.

        Returns
        -------
        Mapping[FeatureKind, torch.Tensor]
            Feature map of a CNN, or patch tokens and any class token of a Vision Transformer, in the shapes of
            ``FeatureKind``.
        """

    @abstractmethod
    def mean(self) -> torch.Tensor:
        """
        Mean of the local features of each image.

        Returns
        -------
        torch.Tensor
            Pooled features, shape (B, D).
        """

    @abstractmethod
    def maximum(self) -> torch.Tensor:
        """
        Maximum of each channel over the local features of each image.

        Returns
        -------
        torch.Tensor
            Pooled features, shape (B, D).
        """

    @abstractmethod
    def generalized_mean(self, power: float) -> torch.Tensor:
        """
        Generalized mean (GeM) of the local features of each image, clamped to be positive.

        Parameters
        ----------
        power : float
            Positive exponent; ``1`` is the mean, and larger ones approach the maximum.

        Returns
        -------
        torch.Tensor
            Pooled features, shape (B, D).
        """
