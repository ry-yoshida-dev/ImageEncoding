from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import batched
from typing import cast

import torch
from array_type import Float32Array
from image_container import HighBitDepth, ImageInput, PILImageContainer
from inference_engine import ModelRuntime, TorchModelRuntime, TorchRuntime
from license_kit import UseAssessment
from PIL import Image
from transformers import BaseImageProcessor, BatchFeature

from .loading import ImageModel, TextModel
from .results import ImageFeatures, TensorLayout
from .settings import EncoderSettings
from .text_encoder import TextEncoder


class ImageEncoder:
    """
    Turns images into global and local features with the backend and features of its settings, on any runtime.

    The image processor of the checkpoint resizes and normalizes the images, on the device of the model, so any
    sizes may be mixed. ``encode_images`` returns NumPy arrays; ``encode_tensors`` leaves the features on the device.
    """

    def __init__(
        self,
        settings: EncoderSettings,
        image_processor: BaseImageProcessor,
        model: ModelRuntime,
        text_encoder: TextEncoder | None,
        use_assessment: UseAssessment | None,
    ) -> None:
        """
        Parameters
        ----------
        settings : EncoderSettings
            Settings the model was made with.
        image_processor : BaseImageProcessor
            Resizing and normalization of the checkpoint.
        model : ModelRuntime
            Model from the arrays of the processor to the tensors the backend returns for ``settings.features``.
        text_encoder : TextEncoder | None
            Text side of a joint image-text checkpoint; None for other backends.
        use_assessment : UseAssessment | None
            Assessment of the intended use; None when none was checked.

        Raises
        ------
        ValueError
            If the model returns other tensors than the settings ask for.
        """
        self._layout: TensorLayout = settings.backend.checkpoint_loader.layout(settings.features)
        names: tuple[str, ...] = self._layout.tensor_names
        if model.output_names != names:
            raise ValueError(
                f"the image encoder must return {names}. got {model.output_names}. "
                + "an export made by another version of this package must be made again."
            )
        self.settings: EncoderSettings = settings
        self.image_processor: BaseImageProcessor = image_processor
        self.text_encoder: TextEncoder | None = text_encoder
        self.use_assessment: UseAssessment | None = use_assessment
        self._model: ModelRuntime = model

    @property
    def is_grid_shared(self) -> bool:
        """
        Whether every image is resized to the same patch grid, whatever its aspect ratio.

        Returns
        -------
        bool
            False for SigLIP 2 NaFlex, which keeps the aspect ratio by giving each image its own grid.
        """
        return "spatial_shapes" not in self._model.input_names

    @classmethod
    def from_models(
        cls,
        settings: EncoderSettings,
        image_model: ImageModel,
        image_processor: BaseImageProcessor,
        text_model: TextModel | None,
        use_assessment: UseAssessment | None,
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
        use_assessment : UseAssessment | None
            Assessment of the intended use; None when none was checked.

        Returns
        -------
        ImageEncoder
            Encoder of the models.

        Raises
        ------
        ValueError
            If the models were loaded for other features than those of the settings.
        """
        runtime: TorchRuntime = TorchRuntime(settings.execution.device, settings.execution.precision)
        return cls(
            settings,
            image_processor,
            TorchModelRuntime(image_model, runtime, image_model.INPUT_NAMES, image_model.output_names),
            None if text_model is None else TextEncoder.from_model(text_model, runtime),
            use_assessment,
        )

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
            If ``images`` is empty or an image has more than 8 bits per channel.
        """
        if not images:
            raise ValueError("images must contain at least one image.")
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
            If an image has more than 8 bits per channel.
        """
        for chunk in self._batches(images):
            yield self._encode(chunk).to_numpy()

    def encode_tensors(
        self, images: torch.Tensor | Sequence[torch.Tensor] | Sequence[ImageInput], *, batch_size: int | None = None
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
        batch_size : int | None
            Most images per forward pass; None for ``settings.execution.batch_size``.

        Returns
        -------
        ImageFeatures[torch.Tensor]
            Float32 features of each image, in input order.

        Raises
        ------
        TypeError
            If tensors and other images are mixed.
        ValueError
            If ``images`` is empty, ``batch_size`` is not positive, a tensor is not ``uint8`` of shape (3, H, W), or an
            image has more than 8 bits per channel.
        """
        if len(images) == 0:
            raise ValueError("images must contain at least one image.")
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {batch_size}")
        return ImageFeatures.concatenate([self._encode(chunk) for chunk in self._batches(images, batch_size)])

    def _batches(
        self, images: Iterable[torch.Tensor | ImageInput], batch_size: int | None = None
    ) -> Iterator[list[Image.Image] | list[torch.Tensor]]:
        for chunk in batched(images, self.settings.execution.batch_size if batch_size is None else batch_size):
            tensors: list[torch.Tensor] = [image for image in chunk if isinstance(image, torch.Tensor)]
            if not tensors:
                yield [
                    PILImageContainer.from_input(image, high_bit_depth=HighBitDepth.RAISE).value
                    for image in chunk
                    if not isinstance(image, torch.Tensor)
                ]
                continue
            if len(tensors) != len(chunk):
                raise TypeError("images must be all tensors or none.")
            for tensor in tensors:
                if tensor.ndim != 3 or tensor.shape[0] != 3 or tensor.dtype != torch.uint8:
                    raise ValueError(
                        f"image tensors must be uint8 of shape (3, H, W). got {tensor.dtype} {tuple(tensor.shape)}"
                    )
            yield tensors

    def _encode(self, images: list[Image.Image] | list[torch.Tensor]) -> ImageFeatures[torch.Tensor]:
        features: BatchFeature = self.image_processor(
            images=images,
            return_tensors="pt",
            device=self._model.tensor_device,
        )
        outputs: dict[str, torch.Tensor] = self._model.run_tensors(
            self._model.select_inputs(cast(Mapping[str, torch.Tensor], features))
        )
        return self._layout.arrange({name: outputs[name].float() for name in self._layout.tensor_names})
