from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .layer_output import LayerOutput


@dataclass(frozen=True, eq=False)
class ImageModelOutput:
    """
    What one forward pass of any image model yields for a batch of images.

    Attributes
    ----------
    last : LayerOutput
        Last layer, after the final normalization of the model, if it has one.
    layers : Sequence[LayerOutput]
        Requested layers, in the order they were requested.
    head : torch.Tensor
        Global features of the model's own head, shape (B, D).
    """

    last: LayerOutput
    layers: Sequence[LayerOutput]
    head: torch.Tensor
