from abc import ABC, abstractmethod
from collections.abc import Mapping

import torch

from ...features import TensorKind


class ModelLayer(ABC):
    """
    One layer of an image model, in the form of its family, which knows its arrays and its global feature.
    """

    @abstractmethod
    def tensors(self) -> Mapping[TensorKind, torch.Tensor]:
        """
        Arrays the layer holds.

        Returns
        -------
        Mapping[TensorKind, torch.Tensor]
            Feature map of a CNN, or patch tokens and any class token of a Vision Transformer, in the shapes of
            ``TensorKind``.
        """

    @abstractmethod
    def global_feature(self) -> torch.Tensor:
        """
        One vector per image: the class token, or the average over the locations of a layer without one.

        Returns
        -------
        torch.Tensor
            Float32 global features, shape (B, D).
        """
