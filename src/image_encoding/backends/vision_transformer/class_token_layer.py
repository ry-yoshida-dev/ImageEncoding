from dataclasses import dataclass
from typing import override

import torch

from ...features import TensorKind
from .token_layer import TokenLayer


@dataclass(frozen=True, eq=False)
class ClassTokenLayer(TokenLayer):
    """
    One layer of a Vision Transformer with a class token, which is global.

    Attributes
    ----------
    class_token : torch.Tensor
        Class token, shape (B, D).
    """

    class_token: torch.Tensor

    @override
    def tensors(self) -> dict[TensorKind, torch.Tensor]:
        return {TensorKind.CLASS_TOKEN: self.class_token, **super().tensors()}

    @override
    def global_feature(self) -> torch.Tensor:
        return self.class_token.float()
