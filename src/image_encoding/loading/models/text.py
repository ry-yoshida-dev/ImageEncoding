from typing import ClassVar

import torch
from transformers import PreTrainedTokenizerBase


class TextModel(torch.nn.Module):
    """
    The text side of a joint image-text checkpoint: a module from tokens to unnormalized text embeddings, with what
    prepares its texts.

    A subclass's ``forward`` takes the arrays of ``INPUT_NAMES`` and returns embeddings of shape (S, E).

    Attributes
    ----------
    INPUT_NAMES : tuple[str, ...]
        Tokenizer arrays ``forward`` takes, by the names ``transformers`` and exported models give them.
    OUTPUT_NAME : str
        Name of the embeddings as the output of the model.
    IS_LOWERCASED : bool
        Whether the model was trained on lowercased texts.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the checkpoint.
    token_limit : int
        Text positions of the model, which every text is padded to.
    logit_scale : float
        Learned factor of cosine similarities between images and texts, already exponentiated.
    logit_bias : float
        Learned offset of the scaled similarities; ``0.0`` for CLIP.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]]
    OUTPUT_NAME: ClassVar[str] = "embedding_vector"
    IS_LOWERCASED: ClassVar[bool]

    def __init__(
        self, tokenizer: PreTrainedTokenizerBase, token_limit: int, *, logit_scale: float, logit_bias: float
    ) -> None:
        """
        Parameters
        ----------
        tokenizer : PreTrainedTokenizerBase
            Tokenizer of the checkpoint.
        token_limit : int
            Text positions of the model.
        logit_scale : float
            Learned factor of cosine similarities between images and texts, already exponentiated, read before
            any cast of the weights.
        logit_bias : float
            Learned offset of the scaled similarities; ``0.0`` for CLIP.
        """
        super().__init__()
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.token_limit: int = token_limit
        self.logit_scale: float = logit_scale
        self.logit_bias: float = logit_bias
