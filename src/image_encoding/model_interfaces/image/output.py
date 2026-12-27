from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch

from ...features import FeatureKind
from .layer_output import LayerOutput


@dataclass(frozen=True, eq=False)
class ImageModelOutput:
    """
    What the network of any image model yields for a batch of images, before features are taken from it.

    Attributes
    ----------
    last : LayerOutput
        Last layer, after the final normalization of the model, if it has one.
    layers : Sequence[LayerOutput]
        Requested layers, in the order they were requested.
    heads : Mapping[FeatureKind, torch.Tensor]
        Vectors only the model itself pools: ``GLOBAL_FEATURE`` for a head that no other pooling equals, and
        ``EMBEDDING`` for a joint image-text model, unnormalized.
    """

    last: LayerOutput
    layers: Sequence[LayerOutput]
    heads: Mapping[FeatureKind, torch.Tensor] = field(default_factory=dict[FeatureKind, torch.Tensor])
