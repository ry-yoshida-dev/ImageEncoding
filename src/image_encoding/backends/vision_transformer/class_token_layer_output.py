from dataclasses import dataclass
from typing import override

import torch

from ...features import FeatureKind
from .layer_output import TokenLayerOutput


@dataclass(frozen=True, eq=False)
class ClassTokenLayerOutput(TokenLayerOutput):
    """
    One layer of a Vision Transformer with a class token, which is global.

    Attributes
    ----------
    class_token : torch.Tensor
        Class token, shape (B, D).
    """

    class_token: torch.Tensor

    @override
    def tensors(self) -> dict[FeatureKind, torch.Tensor]:
        return {FeatureKind.CLASS_TOKEN: self.class_token, **super().tensors()}
