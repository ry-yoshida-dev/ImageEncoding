from abc import abstractmethod
from collections.abc import Mapping
from typing import override

import torch

from ...features import TensorKind
from ...model_interfaces.image import ImageModel, ImageModelInput, LayersAndHeads
from .feature_map_layer import FeatureMapLayer


class FeatureMapImageModel(ImageModel):
    """
    What every CNN shares: layers are the feature maps of the stem and of every stage, used as they are.
    """

    @abstractmethod
    def _feature_maps_and_head(self, pixel_values: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """
        Feature map of every layer, each of shape (B, C, h, w), and the global features the model pools from the last,
        shape (B, D), of preprocessed images of shape (B, 3, H, W).
        """

    @override
    def _run(self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]) -> LayersAndHeads:
        feature_maps, head = self._feature_maps_and_head(inputs[ImageModelInput.PIXEL_VALUES])
        return LayersAndHeads(
            last=FeatureMapLayer(feature_maps[-1]),
            layers=tuple(FeatureMapLayer(feature_maps[layer]) for layer in layers),
            heads={TensorKind.GLOBAL_FEATURE: head},
        )
