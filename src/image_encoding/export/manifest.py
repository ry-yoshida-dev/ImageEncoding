from dataclasses import dataclass, field
from typing import ClassVar, override

from inference_engine import ExportManifest

from ..backends import EncoderBackend
from ..features import FeatureExtraction
from .model_role import ModelRole


@dataclass(frozen=True, kw_only=True)
class ImageEncoderManifest(ExportManifest):
    """
    What an export directory records of its image encoder, whose backend, parameters and features are baked in.

    Attributes
    ----------
    backend : EncoderBackend
        Backend of the exported checkpoint.
    parameters : dict[str, object | None]
        Parameters of the backend, by field name.
    features : FeatureExtraction
        Features the model returns.
    source_weights : str
        Weights the model was exported from, whose licensing bears on the export.
    image_encoder : str
        Image model: its file name in the directory, or its Triton model name.
    """

    MANIFEST_FILE: ClassVar[str] = "image_encoder.json"
    EXPORT_KIND: ClassVar[str] = "image encoder"

    backend: EncoderBackend
    parameters: dict[str, object | None] = field(default_factory=dict)
    features: FeatureExtraction
    source_weights: str
    image_encoder: str

    @override
    def recorded_models(self) -> dict[str, str]:
        return {ModelRole.IMAGE_ENCODER.value: self.image_encoder}
