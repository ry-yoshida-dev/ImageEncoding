from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest


@dataclass(frozen=True, kw_only=True)
class TextEncoderManifest(ExportManifest):
    """
    What an export directory of a joint image-text checkpoint records of its text encoder.

    Attributes
    ----------
    MODEL_NAME : str
        What the file or Triton model of an export is named after.
    text_encoder : str
        Text model: its file name in the directory, or its Triton model name.
    token_limit : int
        Text positions of the model, which every text is padded to.
    is_lowercased : bool
        Whether the model was trained on lowercased texts.
    logit_scale : float
        Learned factor of cosine similarities between images and texts, already exponentiated.
    logit_bias : float
        Learned offset of the scaled similarities; ``0.0`` for CLIP.
    """

    MANIFEST_FILE: ClassVar[str] = "text_encoder.json"
    MODEL_NAME: ClassVar[str] = "text_encoder"
    EXPORT_KIND: ClassVar[str] = "text encoder"

    text_encoder: str
    token_limit: int
    is_lowercased: bool
    logit_scale: float
    logit_bias: float

    @override
    def recorded_models(self) -> dict[str, str]:
        return {self.MODEL_NAME: self.text_encoder}
