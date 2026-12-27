from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest

from ..backends import EncoderBackend
from ..settings import FeatureSettings


@dataclass(frozen=True, kw_only=True)
class ImageEncoderManifest(ExportManifest):
    """
    What an export directory records of its image encoder, whose backend and features are baked in.

    Attributes
    ----------
    MODEL_NAME : str
        What the file or Triton model of an export is named after.
    backend : EncoderBackend
        Backend of the exported checkpoint.
    features : FeatureSettings
        Features the model returns.
    source_weights : str
        Name of the weights the model was exported from, whose licensing bears on the export.
    image_encoder : str
        Image model: its file name in the directory, or its Triton model name.
    """

    MANIFEST_FILE: ClassVar[str] = "image_encoder.json"
    MODEL_NAME: ClassVar[str] = "image_encoder"
    EXPORT_KIND: ClassVar[str] = "image encoder"

    backend: EncoderBackend
    features: FeatureSettings
    source_weights: str
    image_encoder: str

    @override
    def recorded_models(self) -> dict[str, str]:
        return {self.MODEL_NAME: self.image_encoder}
