from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

from ...features import TensorKind
from .model_layer import ModelLayer


@dataclass(frozen=True, eq=False)
class LayersAndHeads:
    """
    What the network of any image model yields for a batch of images, before features are taken from it.

    Attributes
    ----------
    last : ModelLayer
        Last layer, after the final normalization of the model, if it has one.
    layers : Sequence[ModelLayer]
        Requested layers, in the order they were requested.
    heads : Mapping[TensorKind, torch.Tensor]
        Vectors only the model itself pools: ``GLOBAL_FEATURE`` for a head of its own, and
        ``EMBEDDING`` for a joint image-text model, unnormalized.
    """

    last: ModelLayer
    layers: Sequence[ModelLayer]
    heads: Mapping[TensorKind, torch.Tensor] = field(default_factory=dict[TensorKind, torch.Tensor])
