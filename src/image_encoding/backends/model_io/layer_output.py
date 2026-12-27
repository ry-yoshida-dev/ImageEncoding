from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class LayerOutput:
    """
    One layer of an image model, split into what is global and what is local.

    Attributes
    ----------
    class_token : torch.Tensor | None
        Class token of a Vision Transformer layer, shape (B, D), which is global; None for models without one.
    grid : torch.Tensor
        Local features on the image grid, channel first, shape (B, D, h, w): the feature map of a CNN, or the patch
        tokens of a Vision Transformer laid out as the patches lie in the image.
    mask : torch.Tensor | None
        True where ``grid`` holds a patch and False for padding, shape (B, h, w); None when every location is used.
    """

    class_token: torch.Tensor | None
    grid: torch.Tensor
    mask: torch.Tensor | None = None
