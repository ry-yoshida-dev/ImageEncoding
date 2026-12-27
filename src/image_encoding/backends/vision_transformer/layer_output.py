from dataclasses import dataclass
from typing import override

import torch

from ...model_interfaces.image import LayerOutput


@dataclass(frozen=True, eq=False)
class TokenLayerOutput(LayerOutput):
    """
    One layer of a Vision Transformer: patch tokens, which are local, and the class token, which is global.

    The patch tokens are pooled as a sequence, leaving out padding, and laid out on the image grid only as local
    features.

    Attributes
    ----------
    class_token : torch.Tensor | None
        Class token, shape (B, D); None for models without one, such as SigLIP.
    patch_tokens : torch.Tensor
        Patch tokens, row by row of the grid, shape (B, N, D).
    grid_shape : tuple[int, int]
        Rows and columns the patch tokens are laid out in.
    mask : torch.Tensor | None
        True for a patch and False for padding, shape (B, N); None when images are not padded.
    """

    class_token: torch.Tensor | None
    patch_tokens: torch.Tensor
    grid_shape: tuple[int, int]
    mask: torch.Tensor | None

    @override
    def local_feature(self) -> torch.Tensor:
        batch_size, _, width = self.patch_tokens.shape
        return self.patch_tokens.float().transpose(1, 2).reshape(batch_size, width, *self.grid_shape)

    @override
    def mean(self) -> torch.Tensor:
        return self._masked_mean(self.patch_tokens.float())

    @override
    def maximum(self) -> torch.Tensor:
        tokens: torch.Tensor = self.patch_tokens.float()
        if self.mask is not None:
            tokens = tokens.masked_fill(~self.mask.unsqueeze(-1), -torch.inf)
        return tokens.amax(dim=1)

    @override
    def generalized_mean(self, power: float) -> torch.Tensor:
        clamped: torch.Tensor = self.patch_tokens.float().clamp(min=self.GENERALIZED_MEAN_MINIMUM)
        return self._masked_mean(clamped.pow(power)).pow(1.0 / power)

    def _masked_mean(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.mask is None:
            return tokens.mean(dim=1)
        weights: torch.Tensor = self.mask.unsqueeze(-1).to(tokens.dtype)
        return (tokens * weights).sum(dim=1) / weights.sum(dim=1)
