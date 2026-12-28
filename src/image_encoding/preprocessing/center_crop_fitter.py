from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from image_tools import ImagePlacement, ImageSize, PaddedResizer
from PIL.Image import Resampling
from transformers import BaseImageProcessor
from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_utils import SizeDict
from transformers.processing_utils import ImagesKwargs


@dataclass(frozen=True, kw_only=True)
class CenterCropFitter:
    """
    Fits whole images into the center crop of an image processor, in place of its resizing and cropping.

    The processors of CLIP, DINOv2, ResNet and ConvNeXt resize the short side of an image and keep the center, which
    leaves a third or less of an image three times as tall as wide. Here the image is resized until all of it fits into
    that center, with its proportions, and gets margins of the mean color of the processor, which it normalizes to about
    zero. A fitted image has the size the model takes, however long the image is.

    Attributes
    ----------
    PROCESSOR_OPTIONS : ImagesKwargs
        Arguments that make the image processor leave out the steps a fitted image has behind it.
    CONVNEXT_STRETCHED_SIZE : int
        Size from which on ``ConvNextImageProcessor`` stretches images instead of cropping them.
    crop_size : ImageSize
        Size of the center the processor keeps, which every fitted image has.
    resample : Resampling | None
        Filter the processor resizes with; None is its default, bilinear.
    fill_color : tuple[int, int, int]
        RGB color of the margins.
    """

    PROCESSOR_OPTIONS: ClassVar[ImagesKwargs] = {"do_resize": False, "do_center_crop": False}
    CONVNEXT_STRETCHED_SIZE: ClassVar[int] = 384

    crop_size: ImageSize
    resample: Resampling | None
    fill_color: tuple[int, int, int]

    @classmethod
    def from_image_processor(cls, image_processor: BaseImageProcessor) -> "CenterCropFitter | None":
        """
        Make the fitter an image processor needs.

        Parameters
        ----------
        image_processor : BaseImageProcessor
            Image processor of a checkpoint.

        Returns
        -------
        CenterCropFitter | None
            The fitter, or None for a processor that shows images whole, such as by stretching them.
        """
        values: Mapping[str, object] = image_processor.to_dict()
        crop_size: ImageSize | None = cls._cutting_crop_size(values)
        if crop_size is None:
            return None
        means: object = values.get("image_mean")
        red, green, blue = cast(list[float], means) if isinstance(means, list | tuple) else (0.5, 0.5, 0.5)
        resample: object = values.get("resample")
        return cls(
            crop_size=crop_size,
            resample=Resampling(resample) if isinstance(resample, int) else None,
            fill_color=(round(red * 255), round(green * 255), round(blue * 255)),
        )

    def fit(self, image: torch.Tensor) -> torch.Tensor:
        """
        Resize an image into the middle of a canvas of the size of the crop.

        Parameters
        ----------
        image : torch.Tensor
            RGB ``uint8`` image of shape (3, H, W).

        Returns
        -------
        torch.Tensor
            The canvas, ``uint8`` of shape (3, ``crop_size.height``, ``crop_size.width``), on the device of the image.
        """
        place: ImagePlacement = PaddedResizer(size=self.crop_size).placement(
            ImageSize(width=image.shape[2], height=image.shape[1])
        )
        # What every processor resizes with, antialiased. The method of the processor itself may only take its own size.
        resized: torch.Tensor = TorchvisionBackend().resize(
            image, SizeDict(height=place.size.height, width=place.size.width), self.resample
        )
        canvas: torch.Tensor = image.new_empty((3, self.crop_size.height, self.crop_size.width))
        # Filled by channel: a tensor of the color would be uploaded for every image, for which the host waits on MPS.
        for channel, value in zip(canvas, self.fill_color, strict=True):
            channel.fill_(value)
        canvas[:, place.top : place.top + place.size.height, place.left : place.left + place.size.width] = resized
        return canvas

    @classmethod
    def _cutting_crop_size(cls, values: Mapping[str, object]) -> ImageSize | None:
        """
        Size of the center a processor of these settings keeps; None if it cuts nothing off.
        """
        size: Mapping[str, int | None] = cls._sides(values.get("size")) if values.get("do_resize") else {}
        short_side: int | None = size.get("shortest_edge")
        if short_side is not None and isinstance(values.get("crop_pct"), int | float):
            is_stretched: bool = short_side >= cls.CONVNEXT_STRETCHED_SIZE
            return None if is_stretched else ImageSize(width=short_side, height=short_side)
        crop: Mapping[str, int | None] = cls._sides(values.get("crop_size")) if values.get("do_center_crop") else {}
        crop_height, crop_width = crop.get("height"), crop.get("width")
        if crop_height is None or crop_width is None:
            return None
        height, width = size.get("height"), size.get("width")
        # An image stretched to the size of the crop, or less, loses nothing to it.
        if height is not None and width is not None and height <= crop_height and width <= crop_width:
            return None
        return ImageSize(width=crop_width, height=crop_height)

    @staticmethod
    def _sides(size: object) -> Mapping[str, int | None]:
        return cast(Mapping[str, int | None], size) if isinstance(size, Mapping) else {}
