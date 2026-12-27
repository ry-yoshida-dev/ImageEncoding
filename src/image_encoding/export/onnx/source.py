from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from PIL import Image
from transformers import BatchFeature

from ...backends import LoadedModels
from ...features import FeatureExtractor, FeatureKind
from ...model_interfaces.text import TextModel
from ...settings import EncoderSettings
from ..manifest import ImageEncoderManifest
from ..model_role import ModelRole
from ..text_manifest import TextEncoderManifest


@dataclass(frozen=True, kw_only=True, eq=False)
class EncoderOnnxSource(OnnxCheckpointSource[ImageEncoderManifest]):
    """
    What is exported of a loaded checkpoint, whatever its backend: the image encoder, and the text encoder of a joint
    image-text checkpoint.

    The image encoder is ``FeatureExtractor``, the module PyTorch runs, with the features of the settings baked in.
    The image processor, the tokenizer and the manifest of the text encoder are saved with them.

    Attributes
    ----------
    settings : EncoderSettings
        Settings the checkpoint was loaded with.
    loaded : LoadedModels
        Models and processors of the checkpoint.

    Raises
    ------
    ValueError
        If every image has its own patch grid, as in SigLIP 2 NaFlex, whose position embeddings cannot be traced.
    """

    PROBE_COUNT: ClassVar[int] = 2

    settings: EncoderSettings
    loaded: LoadedModels

    def __post_init__(self) -> None:
        if not self.loaded.image_model.IS_GRID_SHARED:
            raise ValueError(
                f"{self.settings.weights} gives every image its own patch grid and cannot be exported to ONNX."
            )

    @override
    def models(self) -> dict[str, OnnxModelSource]:
        """
        Image encoder and, for a joint image-text checkpoint, text encoder.

        Returns
        -------
        dict[str, OnnxModelSource]
            Models by the values of ``ModelRole``.
        """
        models: dict[str, OnnxModelSource] = {ModelRole.IMAGE_ENCODER.value: self._image_encoder()}
        if self.loaded.text_model is not None:
            models[ModelRole.TEXT_ENCODER.value] = self._text_encoder(self.loaded.text_model)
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
        self.loaded.image_processor.save_pretrained(directory)
        text_model: TextModel | None = self.loaded.text_model
        if text_model is None:
            # A directory exported before from a joint image-text checkpoint would otherwise keep its text side.
            (directory / TextEncoderManifest.MANIFEST_FILE).unlink(missing_ok=True)
            return
        text_model.tokenizer.save_pretrained(directory)
        TextEncoderManifest(
            runtime=runtime,
            text_encoder=model_names[ModelRole.TEXT_ENCODER.value],
            token_limit=text_model.token_limit,
            is_lowercased=text_model.IS_LOWERCASED,
            joint_space=text_model.joint_space,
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
            parameters=asdict(self.settings.backend_parameters),
            features=self.settings.features,
            source_weights=self.settings.weights,
            image_encoder=model_names[ModelRole.IMAGE_ENCODER.value],
        )

    def _image_encoder(self) -> OnnxModelSource:
        extractor: FeatureExtractor = FeatureExtractor(
            self.loaded.image_model,
            self.settings.features,
            self.settings.features.outputs(self.settings.backend_parameters.IS_JOINT_SPACE_INCLUDED),
        )
        features: BatchFeature = self.loaded.image_processor(
            images=[Image.new("RGB", (64, 64)) for _ in range(self.PROBE_COUNT)], return_tensors="pt"
        )
        # Weights published in half precision are loaded as such, while exported models take and return float32.
        return OnnxModelSource(
            module=extractor.float(),
            example_inputs={name: features[name] for name in extractor.input_names},
            output_names=extractor.output_names,
        )

    def _text_encoder(self, model: TextModel) -> OnnxModelSource:
        probes: torch.Tensor = torch.ones(self.PROBE_COUNT, model.token_limit, dtype=torch.int64)
        return OnnxModelSource(
            module=model.float(),
            example_inputs={name.value: probes.clone() for name in model.INPUTS},
            output_names=(FeatureKind.EMBEDDING.value,),
        )
