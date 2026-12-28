import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from transformers import BaseImageProcessor


@dataclass(frozen=True, kw_only=True)
class CenterCropPadder:
    """
    Surrounds images with the margins an image processor cuts off, so that it shows them whole.

    The processors of CLIP, DINOv2, ResNet and ConvNeXt resize the short side of an image and keep the center, which
    leaves a third or less of an image three times as tall as wide. The margins have the mean color of the processor,
    which it normalizes to about zero, and the proportions of the image stay as they are.

    Attributes
    ----------
    crop_height : int
        Height of the center the processor keeps.
    crop_width : int
        Width of the center the processor keeps.
    short_side : int
        Length the processor resizes the short side of an image to, before it keeps the center.
    fill_color : tuple[int, int, int]
        RGB color of the margins.
    """

    crop_height: int
    crop_width: int
    short_side: int
    fill_color: tuple[int, int, int]

    # ConvNextImageProcessor stretches images instead of cropping them from this size on.
    CONVNEXT_STRETCHED_SIZE: ClassVar[int] = 384

    @classmethod
    def from_image_processor(cls, image_processor: BaseImageProcessor) -> "CenterCropPadder | None":
        """
        Make the padder an image processor needs.

        Parameters
        ----------
        image_processor : BaseImageProcessor
            Image processor of a checkpoint.

        Returns
        -------
        CenterCropPadder | None
            The padder, or None for a processor that shows images whole, such as by stretching them.
        """
        values: Mapping[str, object] = image_processor.to_dict()
        size: object = values.get("size")
        short_side: object = (
            cast(Mapping[str, object], size).get("shortest_edge") if isinstance(size, Mapping) else None
        )
        if not isinstance(short_side, int) or not values.get("do_resize"):
            return None
        means: object = values.get("image_mean")
        red, green, blue = cast(list[float], means) if isinstance(means, list | tuple) else (0.5, 0.5, 0.5)
        fill_color: tuple[int, int, int] = (round(red * 255), round(green * 255), round(blue * 255))
        crop_fraction: object = values.get("crop_pct")
        if isinstance(crop_fraction, float):
            if short_side >= cls.CONVNEXT_STRETCHED_SIZE:
                return None
            return cls(
                crop_height=short_side,
                crop_width=short_side,
                short_side=int(short_side / crop_fraction),
                fill_color=fill_color,
            )
        crop_size: object = values.get("crop_size")
        if not values.get("do_center_crop") or not isinstance(crop_size, Mapping):
            return None
        sides: Mapping[str, int] = cast(Mapping[str, int], crop_size)
        return cls(crop_height=sides["height"], crop_width=sides["width"], short_side=short_side, fill_color=fill_color)

    def pad(self, image: torch.Tensor) -> torch.Tensor:
        """
        Put an image in the middle of a canvas whose center crop holds all of it.

        Parameters
        ----------
        image : torch.Tensor
            RGB ``uint8`` image of shape (3, H, W).

        Returns
        -------
        torch.Tensor
            The canvas, ``uint8`` of shape (3, H', W'), on the device of the image.
        """
        height, width = image.shape[1:]
        # Image pixels per pixel of the crop, times what the crop leaves of the canvas.
        scale: float = max(height / self.crop_height, width / self.crop_width)
        scale *= self.short_side / min(self.crop_height, self.crop_width)
        canvas_height: int = max(height, math.ceil(scale * self.crop_height))
        canvas_width: int = max(width, math.ceil(scale * self.crop_width))
        canvas: torch.Tensor = torch.empty((3, canvas_height, canvas_width), dtype=image.dtype, device=image.device)
        canvas[:] = torch.tensor(self.fill_color, dtype=image.dtype, device=image.device)[:, None, None]
        top: int = (canvas_height - height) // 2
        left: int = (canvas_width - width) // 2
        canvas[:, top : top + height, left : left + width] = image
        return canvas
