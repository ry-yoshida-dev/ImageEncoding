from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar

import torch

from .input import ImageModelInput
from .output import ImageModelOutput


class ImageModel(torch.nn.Module, ABC):
    """
    The image side of a checkpoint, whose layers come out in the form of its family, CNN or Vision Transformer.

    Layers are numbered from ``0``, the input of the first block, to ``layer_count - 1``, the output of the last.

    Attributes
    ----------
    INPUTS : tuple[ImageModelInput, ...]
        Image processor arrays ``forward`` reads.
    IS_GRID_SHARED : bool
        Whether every image of a batch has the same grid. Otherwise local features have no common shape, and the graph
        cannot be exported to ONNX.
    """

    INPUTS: ClassVar[tuple[ImageModelInput, ...]] = (ImageModelInput.PIXEL_VALUES,)
    IS_GRID_SHARED: ClassVar[bool] = True

    @property
    @abstractmethod
    def layer_count(self) -> int:
        """
        Number of layers that can be requested.

        Returns
        -------
        int
            The input of the first block plus one per block (transformer block or CNN stage).
        """

    @abstractmethod
    def forward(self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]) -> ImageModelOutput:
        """
        Run the model on preprocessed images.

        Parameters
        ----------
        inputs : Mapping[ImageModelInput, torch.Tensor]
            Every array of ``INPUTS``, on the device and in the precision of the model.
        layers : tuple[int, ...]
            Indices of the layers to return, each in ``[0, layer_count)``.

        Returns
        -------
        ImageModelOutput
            Last layer, requested layers and head, with what else the family of the model yields.
        """
