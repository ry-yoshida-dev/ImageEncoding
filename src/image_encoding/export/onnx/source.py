from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from PIL import Image
from transformers import BaseImageProcessor, BatchFeature

from ...loading import ImageModel, TextModel
from ...settings import EncoderSettings
from ..manifest import ImageEncoderManifest
from ..text_manifest import TextEncoderManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class EncoderOnnxSource(OnnxCheckpointSource[ImageEncoderManifest]):
    """
    What is exported of a loaded checkpoint, whatever its backend: the image encoder, and the text encoder of a joint
    image-text checkpoint.

    The image encoder is the ``ImageModel``, the module PyTorch runs, with the features of the settings baked in.
    The image processor, the tokenizer and the manifest of the text encoder are saved with them.

    Attributes
    ----------
    settings : EncoderSettings
        Settings the checkpoint was loaded with.
    image_model : ImageModel
        Image side of the checkpoint.
    image_processor : BaseImageProcessor
        Resizing and normalization of the checkpoint.
    text_model : TextModel | None
        Text side of a joint image-text checkpoint; None for other backends.

    Raises
    ------
    ValueError
        If every image has its own patch grid, as in SigLIP 2 NaFlex, whose position embeddings cannot be traced.
    """

    PROBE_COUNT: ClassVar[int] = 2

    settings: EncoderSettings
    image_model: ImageModel
    image_processor: BaseImageProcessor
    text_model: TextModel | None

    def __post_init__(self) -> None:
        if not self.image_model.IS_GRID_SHARED:
            raise ValueError(
                f"{self.settings.weights.name} gives every image its own patch grid and cannot be exported to ONNX."
            )

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        Image encoder and, for a joint image-text checkpoint, text encoder.

        Returns
        -------
        dict[str, OnnxModelSource]
            Models by the ``MODEL_NAME`` of their manifest.
        """
        models: dict[str, OnnxModelSource] = {ImageEncoderManifest.MODEL_NAME: self._image_encoder()}
        if self.text_model is not None:
            models[TextEncoderManifest.MODEL_NAME] = self._text_encoder(self.text_model)
        return models

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        """
        Save the image processor and, with a text encoder, its tokenizer and manifest.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.
        """
        self.image_processor.save_pretrained(directory)
        if self.text_model is None:
            # A directory exported before from a joint image-text checkpoint would otherwise keep its text side.
            (directory / TextEncoderManifest.MANIFEST_FILE).unlink(missing_ok=True)
            return
        self.text_model.tokenizer.save_pretrained(directory)
        TextEncoderManifest(
            runtime=runtime,
            text_encoder=model_names[TextEncoderManifest.MODEL_NAME],
            token_limit=self.text_model.token_limit,
            is_lowercased=self.text_model.IS_LOWERCASED,
            logit_scale=self.text_model.logit_scale,
            logit_bias=self.text_model.logit_bias,
        ).write(directory)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ImageEncoderManifest:
        """
        Record the settings baked into the image encoder.

        Parameters
        ----------
        runtime : RuntimeKind
            Runtime the models were exported for.
        model_names : Mapping[str, str]
            Name to record of every model, by role.

        Returns
        -------
        ImageEncoderManifest
            Manifest of the image encoder.
        """
        return ImageEncoderManifest(
            runtime=runtime,
            backend=self.settings.backend,
            features=self.settings.features,
            source_weights=self.settings.weights.name,
            image_encoder=model_names[ImageEncoderManifest.MODEL_NAME],
        )

    def _image_encoder(self) -> OnnxModelSource:
        features: BatchFeature = self.image_processor(
            images=[Image.new("RGB", (64, 64)) for _ in range(self.PROBE_COUNT)], return_tensors="pt"
        )
        # Weights published in half precision are loaded as such, while exported models take and return float32.
        return OnnxModelSource(
            module=self.image_model.float(),
            example_inputs={name: features[name] for name in self.image_model.INPUT_NAMES},
            output_names=self.image_model.output_names,
        )

    def _text_encoder(self, model: TextModel) -> OnnxModelSource:
        probes: torch.Tensor = torch.ones(self.PROBE_COUNT, model.token_limit, dtype=torch.int64)
        return OnnxModelSource(
            module=model.float(),
            example_inputs={name: probes.clone() for name in model.INPUT_NAMES},
            output_names=(model.OUTPUT_NAME,),
        )
