from typing import ClassVar

import torch
from transformers import PreTrainedTokenizerBase

from ..joint_space import JointSpace
from .model_io import TextModelInput


class TextModel(torch.nn.Module):
    """
    The text side of a joint image-text checkpoint: a module from tokens to unnormalized text embeddings, with what
    prepares its texts and compares its embeddings.

    A subclass's ``forward`` takes the arrays of ``INPUTS`` by name and returns embeddings of shape (S, E).

    Attributes
    ----------
    INPUTS : tuple[TextModelInput, ...]
        Tokenizer arrays ``forward`` takes.
    IS_LOWERCASED : bool
        Whether the model was trained on lowercased texts.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the checkpoint.
    token_limit : int
        Text positions of the model, which every text is padded to.
    joint_space : JointSpace
        How image and text embeddings compare.
    """

    INPUTS: ClassVar[tuple[TextModelInput, ...]]
    IS_LOWERCASED: ClassVar[bool]

    def __init__(self, tokenizer: PreTrainedTokenizerBase, token_limit: int, joint_space: JointSpace) -> None:
        """
        Parameters
        ----------
        tokenizer : PreTrainedTokenizerBase
            Tokenizer of the checkpoint.
        token_limit : int
            Text positions of the model.
        joint_space : JointSpace
            How image and text embeddings compare, read before any cast of the weights.
        """
        super().__init__()
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.token_limit: int = token_limit
        self.joint_space: JointSpace = joint_space
