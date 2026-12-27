from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest

from ..joint_space import JointSpace
from .model_role import ModelRole


@dataclass(frozen=True, kw_only=True)
class TextEncoderManifest(ExportManifest):
    """
    What an export directory of a joint image-text checkpoint records of its text encoder and its joint space.

    Attributes
    ----------
    text_encoder : str
        Text model: its file name in the directory, or its Triton model name.
    token_limit : int
        Text positions of the model, which every text is padded to.
    is_lowercased : bool
        Whether the model was trained on lowercased texts.
    joint_space : JointSpace
        How image and text embeddings compare.
    """

    MANIFEST_FILE: ClassVar[str] = "text_encoder.json"
    EXPORT_KIND: ClassVar[str] = "text encoder"

    text_encoder: str
    token_limit: int
    is_lowercased: bool
    joint_space: JointSpace

    @override
    def recorded_models(self) -> dict[str, str]:
        return {ModelRole.TEXT_ENCODER.value: self.text_encoder}
