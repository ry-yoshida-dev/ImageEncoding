from abc import abstractmethod
from typing import override

import torch

from ...loading import ImageModel
from ...results import CnnFeatures, ImageFeatures


class FeatureMapImageModel(ImageModel):
    """
    What every CNN shares: layers are the feature maps of the stem and of every stage, used as they are.
    """

    @abstractmethod
    def _feature_maps_and_embedding(
        self, pixel_values: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor | None]:
        """
        Feature map of every layer, each of shape (B, C, h, w), and the embedding the model makes from the last, shape
        (B, E), or None, of preprocessed images of shape (B, 3, H, W).
        """

    @override
    def _run(self, pixel_values: torch.Tensor, layers: tuple[int, ...]) -> ImageFeatures[torch.Tensor]:
        feature_maps, embedding = self._feature_maps_and_embedding(pixel_values)
        return ImageFeatures(
            last=CnnFeatures(feature_maps[-1].float()),
            layers={layer: CnnFeatures(feature_maps[layer].float()) for layer in layers},
            embedding=None if embedding is None else embedding.float(),
        )
