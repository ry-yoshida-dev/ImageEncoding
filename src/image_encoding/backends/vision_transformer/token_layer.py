from dataclasses import dataclass
from typing import override

import torch

from ...features import TensorKind
from ...model_interfaces.image import ModelLayer


@dataclass(frozen=True, eq=False)
class TokenLayer(ModelLayer):
    """
    One layer of a Vision Transformer without a class token, such as SigLIP: patch tokens, which are local.

    The patch tokens are averaged as a sequence, leaving out padding, and laid out on the image grid only when returned.

    Attributes
    ----------
    patch_tokens : torch.Tensor
        Patch tokens, row by row of the grid, shape (B, N, D).
    grid_shape : tuple[int, int]
        Rows and columns the patch tokens are laid out in.
    mask : torch.Tensor | None
        True for a patch and False for padding, shape (B, N); None when images are not padded.
    """

    patch_tokens: torch.Tensor
    grid_shape: tuple[int, int]
    mask: torch.Tensor | None

    @override
    def tensors(self) -> dict[TensorKind, torch.Tensor]:
        batch_size, _, width = self.patch_tokens.shape
        return {TensorKind.PATCH_TOKENS: self.patch_tokens.reshape(batch_size, *self.grid_shape, width)}

    @override
    def global_feature(self) -> torch.Tensor:
        tokens: torch.Tensor = self.patch_tokens.float()
        if self.mask is None:
            return tokens.mean(dim=1)
        weights: torch.Tensor = self.mask.unsqueeze(-1).to(tokens.dtype)
        return (tokens * weights).sum(dim=1) / weights.sum(dim=1)
