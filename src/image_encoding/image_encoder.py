from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import batched
from typing import cast

import numpy as np
import torch
from array_type import BoolArray, Float32Array, FloatArray, IndexArray
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ChannelOrder, HighBitDepth, ImageBatch, ImageInput, PILImageContainer
from image_tools import ImageSize, WholePixelCropper
from inference_engine import ModelRuntime, TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from PIL import Image
from transformers import BaseImageProcessor, BatchFeature
from transformers.processing_utils import ImagesKwargs

from .loading import ImageModel, TextModel
from .preprocessing import CenterCropFitter, ShortSideResize
from .results import ImageFeatures, TensorLayout
from .settings import EncoderSettings
from .text_encoder import TextEncoder


@dataclass(frozen=True, eq=False, kw_only=True)
class ImageEncoder:
    """
    Turns images into global and local features with the backend and features of its settings, on any runtime.

    The image processor of the checkpoint resizes and normalizes the images, on the device of the model, so any
    sizes may be mixed. ``encode_images`` returns NumPy arrays; ``encode_tensors`` leaves the features on the device.
    ``encode_boxes`` and ``encode_box_tensors`` do the same for boxes in images.

    Attributes
    ----------
    settings : EncoderSettings
        Settings the model was made with.
    image_processor : BaseImageProcessor
        Resizing and normalization of the checkpoint.
    model : ModelRuntime
        Model from the arrays of the processor to the tensors the backend returns for ``settings.features``.
    license : LicenseExpression
        License of the weights with the terms of their training datasets.
    text_encoder : TextEncoder | None
        Text side of a joint image-text checkpoint; None for other backends.

    Raises
    ------
    ValueError
        If the model returns other tensors than the settings ask for.
    """

    settings: EncoderSettings
    image_processor: BaseImageProcessor
    model: ModelRuntime
    license: LicenseExpression
    text_encoder: TextEncoder | None = None

    def __post_init__(self) -> None:
        names: tuple[str, ...] = self._layout.tensor_names
        if self.model.output_names != names:
            raise ValueError(
                f"the image encoder must return {names}. got {self.model.output_names}. "
                + "an export made by another version of this package must be made again."
            )

    @property
    def is_grid_shared(self) -> bool:
        """
        Whether every image is resized to the same patch grid, whatever its aspect ratio.

        Returns
        -------
        bool
            False for SigLIP 2 NaFlex, which keeps the aspect ratio by giving each image its own grid.
        """
        return "spatial_shapes" not in self.model.input_names

    @classmethod
    def from_models(
        cls,
        settings: EncoderSettings,
        image_model: ImageModel,
        image_processor: BaseImageProcessor,
        text_model: TextModel | None,
        license: LicenseExpression,
    ) -> "ImageEncoder":
        """
        Run loaded models with PyTorch, on the device and precision of the settings.

        Parameters
        ----------
        settings : EncoderSettings
            Settings with ``execution.runtime`` ``PYTORCH``.
        image_model : ImageModel
            Image side of the checkpoint, moved in place.
        image_processor : BaseImageProcessor
            Resizing and normalization of the checkpoint.
        text_model : TextModel | None
            Text side of a joint image-text checkpoint, moved in place; None for other backends.
        license : LicenseExpression
            License of the weights with the terms of their training datasets.

        Returns
        -------
        ImageEncoder
            Encoder of the models.

        Raises
        ------
        ValueError
            If the models were loaded for other features than those of the settings.
        """
        placement: TorchDevicePlacement = TorchDevicePlacement(settings.execution.device, settings.execution.precision)
        return cls(
            settings=settings,
            image_processor=image_processor,
            model=TorchModelRuntime(image_model, placement, image_model.INPUT_NAMES, image_model.output_names),
            text_encoder=None if text_model is None else TextEncoder.from_model(text_model, placement),
            license=license,
        )

    def check_image_size(self, image_size: ImageSize) -> None:
        """
        Refuse an image too elongated for the image processor, as all methods that encode whole images do.

        Parameters
        ----------
        image_size : ImageSize
            Size of an image.

        Raises
        ------
        ValueError
            If the image processor would resize the image to more than ``ShortSideResize.MAXIMUM_PIXELS``, which takes a
            long side thousands of times the short one.
        """
        if self._short_side_resize is not None:
            self._short_side_resize.check(image_size)

    def encode(self, image: ImageInput) -> ImageFeatures[Float32Array]:
        """
        Encode a single image.

        Parameters
        ----------
        image : ImageInput
            PIL image of any 8-bit mode, or an ``image_container`` container.

        Returns
        -------
        ImageFeatures[Float32Array]
            Features of the image, one row.
        """
        return self.encode_images([image])

    def encode_images(self, images: Sequence[ImageInput]) -> ImageFeatures[Float32Array]:
        """
        Encode many images into NumPy features, processed in mini-batches.

        Parameters
        ----------
        images : Sequence[ImageInput]
            PIL images of any 8-bit mode, or ``image_container`` containers, of any size.

        Returns
        -------
        ImageFeatures[Float32Array]
            Features of each image, in input order.

        Raises
        ------
        ValueError
            If ``images`` is empty, or an image has no pixels, more than 8 bits per channel or a size that
            ``check_image_size`` refuses.
        """
        if not images:
            raise ValueError("images must contain at least one image.")
        self._check_before_encoding(images)
        # Each mini-batch is copied to the host before the next runs, so the device holds the features of one.
        return ImageFeatures.concatenate([self._encode(chunk).cpu() for chunk in self._batches(images)]).to_numpy()

    def iter_encode_images(self, images: Iterable[ImageInput]) -> Iterator[ImageFeatures[Float32Array]]:
        """
        Encode a stream of images lazily, one mini-batch of ``batch_size`` images at a time.

        Parameters
        ----------
        images : Iterable[ImageInput]
            Images, e.g. read one by one from files.

        Yields
        ------
        ImageFeatures[Float32Array]
            Features of one mini-batch, in input order.

        Raises
        ------
        ValueError
            If an image has no pixels, more than 8 bits per channel or a size that ``check_image_size`` refuses.
        """
        for chunk in self._batches(images):
            yield self._encode(chunk).to_numpy()

    def encode_tensors(
        self, images: torch.Tensor | Sequence[torch.Tensor] | Sequence[ImageInput]
    ) -> ImageFeatures[torch.Tensor]:
        """
        Encode images in mini-batches, keeping the features on the device of the model.

        Crops of several frames are given as one flat sequence, whatever their sizes and frames; tensors already on the
        device never pass through the host.

        Parameters
        ----------
        images : torch.Tensor | Sequence[torch.Tensor] | Sequence[ImageInput]
            RGB ``uint8`` tensors of shape (3, H, W), or a batch of shape (B, 3, H, W); or PIL images and
            ``image_container`` containers, as ``encode_images`` takes.

        Returns
        -------
        ImageFeatures[torch.Tensor]
            Float32 features of each image, in input order.

        Raises
        ------
        TypeError
            If tensors and other images are mixed.
        ValueError
            If ``images`` is empty, a tensor is not ``uint8`` of shape (3, H, W), or an image has no pixels, more than
            8 bits per channel or a size that ``check_image_size`` refuses.
        """
        if len(images) == 0:
            raise ValueError("images must contain at least one image.")
        self._check_before_encoding(images)
        return ImageFeatures.concatenate([self._encode(chunk) for chunk in self._batches(images)])

    def encode_boxes(
        self, images: Sequence[ImageInput], boxes: Boxes2D[FloatArray], image_indices: IndexArray
    ) -> ImageFeatures[Float32Array]:
        """
        Encode what boxes in images show into NumPy features, processed in mini-batches.

        Images on the host are cropped there, one at a time, so the device only holds the crops of one mini-batch.

        Parameters
        ----------
        images : Sequence[ImageInput]
            PIL images of any 8-bit mode, or ``image_container`` containers, of any size.
        boxes : Boxes2D[FloatArray]
            Boxes of all images in any format, in image pixels, shape (N, 4).
        image_indices : IndexArray
            Position in ``images`` of the image of each box, shape (N,).

        Returns
        -------
        ImageFeatures[Float32Array]
            Features of each box, in box order. A box is cropped with every pixel it touches, and encoded whole unless
            ``settings.is_box_shown_whole`` is False; one that shows no part of its image keeps its row, with the
            features of the nearest pixel.

        Raises
        ------
        ValueError
            If there are no boxes, a coordinate is not a number, ``image_indices`` does not have one index per box, or
            an image with a box has no pixels or more than 8 bits per channel, or a box is cut like an image
            (``is_box_shown_whole`` False) and has a size that ``check_image_size`` refuses.
        IndexError
            If an image index is negative or not below the number of images.
        """
        if len(boxes) == 0:
            raise ValueError("boxes must contain at least one box.")
        if image_indices.shape != (len(boxes),):
            raise ValueError(f"image_indices must have shape ({len(boxes)},). got {image_indices.shape}")
        if np.any((image_indices < 0) | (image_indices >= len(images))):
            raise IndexError(
                f"image_indices must be from 0 to {len(images) - 1}. got {image_indices.min()} to {image_indices.max()}"
            )
        # Checked for all boxes and images here, as they are cropped one image at a time between the mini-batches.
        corners: FloatArray = boxes.to_format(Box2DFormat.XYXY)
        is_nan: BoolArray = np.isnan(corners).any(axis=1)
        if is_nan.any():
            raise ValueError(f"boxes must be numbers. got nan in rows {np.flatnonzero(is_nan)}")
        self._check_images([images[int(index)] for index in np.unique(image_indices)])
        by_image: IndexArray = np.argsort(image_indices, kind="stable")
        crops: Iterator[torch.Tensor] = self._iter_crops(images, corners, image_indices, by_image)
        features: ImageFeatures[torch.Tensor] = ImageFeatures.concatenate(
            [part.cpu() for part in self._iter_encode_crops(crops)]
        )
        return features.select(torch.from_numpy(np.argsort(by_image))).to_numpy()

    def encode_box_tensors(
        self, images: ImageBatch, boxes: Boxes2D[torch.Tensor], image_indices: torch.Tensor
    ) -> ImageFeatures[torch.Tensor]:
        """
        Encode what boxes in images show, keeping images and features on the device of the model.

        The host waits for the device once, for the corners of all boxes.

        Parameters
        ----------
        images : ImageBatch
            Images of any sizes in RGB or BGR order.
        boxes : Boxes2D[torch.Tensor]
            Boxes of all images in any format, in image pixels, shape (N, 4).
        image_indices : torch.Tensor
            ``int64`` image of each box, shape (N,), on the device of the boxes.

        Returns
        -------
        ImageFeatures[torch.Tensor]
            Float32 features of each box, in box order, as ``encode_boxes`` describes them.

        Raises
        ------
        ValueError
            If there are no boxes, a coordinate is not a number, ``image_indices`` does not have one index per box, or
            the images are neither RGB nor BGR, or a box is cut like an image (``is_box_shown_whole`` False) and has a
            size that ``check_image_size`` refuses.
        IndexError
            If an image index is negative or not below the number of images.
        """
        if images.channel_order not in (ChannelOrder.RGB, ChannelOrder.BGR):
            raise ValueError(f"the channel order must be rgb or bgr. got {images.channel_order.value}")
        if len(boxes) == 0:
            raise ValueError("boxes must contain at least one box.")
        crops: Iterable[torch.Tensor] = WholePixelCropper.crop(images, boxes, image_indices)
        if images.channel_order is ChannelOrder.BGR:
            # The crops are views of the images. Flipping copies them, so it waits for the mini-batch of each crop.
            crops = (crop.flip(0) for crop in crops)
        return ImageFeatures.concatenate(list(self._iter_encode_crops(crops)))

    def _iter_encode_crops(self, crops: Iterable[torch.Tensor]) -> Iterator[ImageFeatures[torch.Tensor]]:
        fitter: CenterCropFitter | None = self._box_fitter
        # Crops are views of their images. They are copied, by fitting or as they are, so that a mini-batch of them does
        # not keep all of its images in memory. Those on the host are fitted there, which is faster than uploading them
        # at their own size.
        prepared: Iterator[torch.Tensor] = (crop.contiguous() if fitter is None else fitter.fit(crop) for crop in crops)
        for chunk in self._batches(prepared):
            yield self._encode(chunk, is_fitted=fitter is not None)

    @staticmethod
    def _iter_crops(
        images: Sequence[ImageInput], corners: FloatArray, image_indices: IndexArray, by_image: IndexArray
    ) -> Iterator[torch.Tensor]:
        """
        Crop the boxes of ``corners`` in the order ``by_image``, which sorts them by image, converting each image once.
        """
        starts: IndexArray = np.flatnonzero(np.diff(image_indices[by_image])) + 1
        for rows in np.split(by_image, starts):
            image: ImageBatch = ImageBatch.from_inputs(
                [images[int(image_indices[rows[0]])]], high_bit_depth=HighBitDepth.RAISE
            )
            yield from WholePixelCropper.crop(
                image,
                Boxes2D(torch.tensor(corners[rows]), Box2DFormat.XYXY),
                torch.zeros(len(rows), dtype=torch.int64),
            )

    @cached_property
    def _box_fitter(self) -> CenterCropFitter | None:
        if not self.settings.is_box_shown_whole:
            return None
        return CenterCropFitter.from_image_processor(self.image_processor)

    @cached_property
    def _short_side_resize(self) -> ShortSideResize | None:
        return ShortSideResize.from_image_processor(self.image_processor)

    @cached_property
    def _layout(self) -> TensorLayout:
        return self.settings.backend.checkpoint_loader.layout(self.settings.features)

    def _batches(self, images: Iterable[torch.Tensor | ImageInput]) -> Iterator[list[Image.Image] | list[torch.Tensor]]:
        for chunk in batched(images, self.settings.execution.batch_size):
            self._check_whole_images(chunk)
            tensors: list[torch.Tensor] = [image for image in chunk if isinstance(image, torch.Tensor)]
            yield tensors or [
                PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.RAISE).value
                for image in chunk
                if not isinstance(image, torch.Tensor)
            ]

    def _check_before_encoding(self, images: torch.Tensor | Sequence[torch.Tensor] | Sequence[ImageInput]) -> None:
        # Another sequence may read an image each time it is asked for one; its images are checked by mini-batch.
        if isinstance(images, torch.Tensor | list | tuple):
            self._check_whole_images(list(images))

    def _check_whole_images(self, images: Sequence[torch.Tensor | ImageInput]) -> None:
        self._check_images(images)
        for image in images:
            width, height = (image.shape[2], image.shape[1]) if isinstance(image, torch.Tensor) else image.size
            self.check_image_size(ImageSize(width=width, height=height))

    @staticmethod
    def _check_images(images: Sequence[torch.Tensor | ImageInput]) -> None:
        """
        Refuse images that cannot be encoded, by their types and sizes alone, without reading pixels.
        """
        if len({isinstance(image, torch.Tensor) for image in images}) > 1:
            raise TypeError("images must be all tensors or none.")
        for image in images:
            if isinstance(image, torch.Tensor):
                if image.ndim != 3 or image.shape[0] != 3 or image.numel() == 0 or image.dtype != torch.uint8:
                    raise ValueError(
                        f"image tensors must be uint8 of shape (3, H, W). got {image.dtype} {tuple(image.shape)}"
                    )
                continue
            if 0 in image.size:
                raise ValueError(f"images must have pixels. got the size {image.size}")
            if isinstance(image, Image.Image) and HighBitDepth.is_high_bit_depth(image):
                raise ValueError(f"images must have 8 bits per channel. got the mode {image.mode}")

    def _encode(
        self, images: list[Image.Image] | list[torch.Tensor], *, is_fitted: bool = False
    ) -> ImageFeatures[torch.Tensor]:
        """
        Encode one mini-batch, which the image processor resizes unless ``CenterCropFitter`` already did.
        """
        options: ImagesKwargs = {"return_tensors": "pt", "device": self.model.tensor_device}
        if is_fitted:
            options |= CenterCropFitter.PROCESSOR_OPTIONS
        features: BatchFeature = self.image_processor(images=images, **options)
        outputs: dict[str, torch.Tensor] = self.model.run_tensors(
            self.model.select_inputs(cast(Mapping[str, torch.Tensor], features))
        )
        return self._layout.arrange({name: outputs[name].float() for name in self._layout.tensor_names})
