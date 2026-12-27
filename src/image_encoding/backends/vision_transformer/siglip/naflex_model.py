from collections.abc import Mapping
from typing import ClassVar, override

import torch

from ....model_interfaces.image import ImageModelInput
from .model import SiglipImageModel


class NaflexImageModel(SiglipImageModel):
    """
    The image side of SigLIP 2 NaFlex, which reads flattened patches, padded to the most an image may have.

    Every image has its own patch grid, so its patch tokens are kept in one row, with a mask of the padding, for pooling
    only.
    """

    INPUTS: ClassVar[tuple[ImageModelInput, ...]] = (
        ImageModelInput.PIXEL_VALUES,
        ImageModelInput.PIXEL_ATTENTION_MASK,
        ImageModelInput.SPATIAL_SHAPES,
    )
    IS_GRID_SHARED: ClassVar[bool] = False

    @override
    def _patch_mask(self, inputs: Mapping[ImageModelInput, torch.Tensor]) -> torch.Tensor:
        return inputs[ImageModelInput.PIXEL_ATTENTION_MASK]

    @override
    def _grid_shape(self, inputs: Mapping[ImageModelInput, torch.Tensor]) -> tuple[int, int]:
        return 1, inputs[ImageModelInput.PIXEL_VALUES].shape[1]
