from collections.abc import Sequence
from dataclasses import dataclass

import torch

from .layer_output import LayerOutput


@dataclass(frozen=True, eq=False)
class ImageModelOutput:
    """
    What one forward pass of an image model yields for a batch of images.

    Attributes
    ----------
    last : LayerOutput
        Last layer, after the final normalization of the model, if it has one.
    layers : tuple[LayerOutput, ...]
        Requested layers, in the order they were requested.
    head : torch.Tensor
        Global features of the model's own head, shape (B, D).
    embedding : torch.Tensor | None
        Image embeddings in the joint image-text space, shape (B, E), unnormalized; None for models without one.
    """

    last: LayerOutput
    layers: tuple[LayerOutput, ...]
    head: torch.Tensor
    embedding: torch.Tensor | None

    @classmethod
    def of_feature_maps(
        cls, feature_maps: Sequence[torch.Tensor], layers: tuple[int, ...], head: torch.Tensor
    ) -> "ImageModelOutput":
        """
        Output of a CNN, whose layers are feature maps: local features as they are, without a class token.

        Parameters
        ----------
        feature_maps : Sequence[torch.Tensor]
            Feature map of every layer, each of shape (B, D, h, w).
        layers : tuple[int, ...]
            Indices of the requested layers.
        head : torch.Tensor
            Pooled last feature map, shape (B, D).

        Returns
        -------
        ImageModelOutput
            The last and the requested feature maps, and the head.
        """
        return cls(
            last=LayerOutput(class_token=None, grid=feature_maps[-1]),
            layers=tuple(LayerOutput(class_token=None, grid=feature_maps[layer]) for layer in layers),
            head=head,
            embedding=None,
        )
