from dataclasses import dataclass
from typing import override

import torch

from ...features import TensorKind
from ...model_interfaces.image import ModelLayer


@dataclass(frozen=True, eq=False)
class FeatureMapLayer(ModelLayer):
    """
    One layer of a CNN: a feature map, whose every location is local and which has no class token or padding.

    Attributes
    ----------
    feature_map : torch.Tensor
        Output of the stem or of a stage, shape (B, D, h, w).
    """

    feature_map: torch.Tensor

    @override
    def tensors(self) -> dict[TensorKind, torch.Tensor]:
        return {TensorKind.FEATURE_MAP: self.feature_map}

    @override
    def global_feature(self) -> torch.Tensor:
        return self.feature_map.float().mean(dim=(2, 3))
