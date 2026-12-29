from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, cast

from image_tools import ImageSize
from transformers import BaseImageProcessor

from .center_crop_fitter import CenterCropFitter


@dataclass(frozen=True, kw_only=True)
class ShortSideResize:
    """
    The step in which an image processor resizes the short side of an image to a length, however long the other gets.

    The processors of CLIP, DINOv2, ResNet and ConvNeXt do so before they crop, and hold the whole resized image in
    memory: 3.8 GB for an image of 1 x 20000 pixels and a short side of 256, of which they keep a square.

    Attributes
    ----------
    MAXIMUM_PIXELS : int
        Most pixels of a resized image, which take 512 MB: as many as Pillow opens by default. With a short side of 256,
        the long side of an image may be 2730 times the short one.
    short_side : int
        Length the short side is resized to.
    """

    MAXIMUM_PIXELS: ClassVar[int] = 178_956_970

    short_side: int

    @classmethod
    def from_image_processor(cls, image_processor: BaseImageProcessor) -> "ShortSideResize | None":
        """
        Read the step from an image processor.

        Parameters
        ----------
        image_processor : BaseImageProcessor
            Image processor of a checkpoint.

        Returns
        -------
        ShortSideResize | None
            The step, or None for a processor that bounds the long side too, such as by stretching images.
        """
        values: Mapping[str, object] = image_processor.to_dict()
        size: object = values.get("size")
        if not values.get("do_resize") or not isinstance(size, Mapping):
            return None
        sides: Mapping[str, int | None] = cast(Mapping[str, int | None], size)
        short_side: int | None = sides.get("shortest_edge")
        if short_side is None or sides.get("longest_edge") is not None:
            return None
        crop_fraction: object = values.get("crop_pct")
        if not isinstance(crop_fraction, int | float):
            return cls(short_side=short_side)
        if short_side >= CenterCropFitter.CONVNEXT_STRETCHED_SIZE:
            return None
        return cls(short_side=int(short_side / crop_fraction))

    def check(self, image_size: ImageSize) -> None:
        """
        Refuse an image so elongated that it would be resized to more than ``MAXIMUM_PIXELS``.

        Parameters
        ----------
        image_size : ImageSize
            Size of the image.

        Raises
        ------
        ValueError
            If the image is too elongated.
        """
        longer_side: int = max(image_size.width, image_size.height)
        shorter_side: int = min(image_size.width, image_size.height)
        if self.short_side**2 * longer_side > self.MAXIMUM_PIXELS * shorter_side:
            raise ValueError(
                f"an image of {image_size.width}x{image_size.height} is too elongated for the model, which resizes "
                + f"the shorter side to {self.short_side} pixels: the longer side may be at most "
                + f"{self.MAXIMUM_PIXELS // self.short_side**2} times the shorter one."
            )
