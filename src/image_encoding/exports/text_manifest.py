from dataclasses import dataclass
from typing import ClassVar, override

from inference_engine import ExportManifest

from ..joint_space import JointSpace
from .graph_role import GraphRole


@dataclass(frozen=True, kw_only=True)
class TextEncoderManifest(ExportManifest):
    """
    What an export directory of a joint image-text checkpoint records of its text graph and its joint space.

    Attributes
    ----------
    text_encoder : str
        Text graph: its file name in the directory, or its Triton model name.
    token_limit : int
        Text positions of the graph, which every text is padded to.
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
    def recorded_graphs(self) -> dict[str, str]:
        return {GraphRole.TEXT_ENCODER.value: self.text_encoder}
