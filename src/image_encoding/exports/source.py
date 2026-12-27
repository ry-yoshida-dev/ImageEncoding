from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, override

import torch
from inference_engine import OnnxCheckpointSource, OnnxModelSource, RuntimeKind
from PIL import Image
from transformers import BatchFeature

from ..backends import LoadedModels, TextModel
from ..features import FeatureExtractor, FeatureKind
from ..settings import EncoderSettings
from .graph_role import GraphRole
from .manifest import ImageEncoderManifest
from .text_manifest import TextEncoderManifest


@dataclass(frozen=True, eq=False)
class EncoderExportSource(OnnxCheckpointSource[ImageEncoderManifest]):
    """
    The models of an encoder as ``OnnxCheckpointExporter`` exports them, with their processors and manifests.

    Attributes
    ----------
    settings : EncoderSettings
        Settings of the checkpoint, whose features are baked into the image graph.
    loaded_models : LoadedModels
        Models of the checkpoint.
    """

    PROBE_COUNT: ClassVar[int] = 2

    settings: EncoderSettings
    loaded_models: LoadedModels

    @override
    def models(self) -> Mapping[str, OnnxModelSource]:
        models: dict[str, OnnxModelSource] = {GraphRole.IMAGE_ENCODER: self._image_model()}
        if self.loaded_models.text_model is not None:
            models[GraphRole.TEXT_ENCODER] = self._text_model(self.loaded_models.text_model)
        return models

    @override
    def save_companions(self, directory: Path, runtime: RuntimeKind, model_names: Mapping[str, str]) -> None:
        self.loaded_models.image_processor.save_pretrained(directory)
        text_model: TextModel | None = self.loaded_models.text_model
        if text_model is None:
            # A directory exported before from a joint image-text checkpoint would otherwise keep its text side.
            (directory / TextEncoderManifest.MANIFEST_FILE).unlink(missing_ok=True)
            return
        text_model.tokenizer.save_pretrained(directory)
        TextEncoderManifest(
            runtime=runtime,
            text_encoder=model_names[GraphRole.TEXT_ENCODER],
            token_limit=text_model.token_limit,
            is_lowercased=text_model.IS_LOWERCASED,
            joint_space=text_model.joint_space,
        ).write(directory)

    @override
    def manifest(self, runtime: RuntimeKind, model_names: Mapping[str, str]) -> ImageEncoderManifest:
        return ImageEncoderManifest(
            runtime=runtime,
            backend=self.settings.backend,
            parameters=asdict(self.settings.backend_parameters),
            features=self.settings.features,
            source_weights=self.settings.weights,
            image_encoder=model_names[GraphRole.IMAGE_ENCODER],
        )

    def _image_model(self) -> OnnxModelSource:
        extractor: FeatureExtractor = FeatureExtractor(
            self.loaded_models.image_model,
            self.settings.features,
            self.settings.features.outputs(self.settings.backend_parameters.IS_JOINT_SPACE_INCLUDED),
        )
        features: BatchFeature = self.loaded_models.image_processor(
            images=[Image.new("RGB", (64, 64)) for _ in range(self.PROBE_COUNT)], return_tensors="pt"
        )
        # Weights published in half precision are loaded as such, while exported graphs take and return float32.
        return OnnxModelSource(
            module=extractor.float(),
            example_inputs={name: features[name] for name in extractor.input_names},
            output_names=extractor.output_names,
        )

    def _text_model(self, model: TextModel) -> OnnxModelSource:
        probes: torch.Tensor = torch.ones(self.PROBE_COUNT, model.token_limit, dtype=torch.int64)
        return OnnxModelSource(
            module=model.float(),
            example_inputs={name.value: probes.clone() for name in model.INPUTS},
            output_names=(FeatureKind.EMBEDDING.value,),
        )
