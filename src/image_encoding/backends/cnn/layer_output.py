from dataclasses import dataclass
from typing import override

import torch

from ...features import FeatureKind
from ...model_interfaces.image import LayerOutput


@dataclass(frozen=True, eq=False)
class FeatureMapLayerOutput(LayerOutput):
    """
    One layer of a CNN: a feature map, whose every location is local and which has no class token or padding.

    Attributes
    ----------
    feature_map : torch.Tensor
        Output of the stem or of a stage, shape (B, D, h, w).
    """

    feature_map: torch.Tensor

    @override
    def tensors(self) -> dict[FeatureKind, torch.Tensor]:
        return {FeatureKind.FEATURE_MAP: self.feature_map}

    @override
    def mean(self) -> torch.Tensor:
        return self.feature_map.float().mean(dim=(2, 3))

    @override
    def maximum(self) -> torch.Tensor:
        return self.feature_map.float().amax(dim=(2, 3))

    @override
    def generalized_mean(self, power: float) -> torch.Tensor:
        clamped: torch.Tensor = self.feature_map.float().clamp(min=self.GENERALIZED_MEAN_MINIMUM)
        return clamped.pow(power).mean(dim=(2, 3)).pow(1.0 / power)
