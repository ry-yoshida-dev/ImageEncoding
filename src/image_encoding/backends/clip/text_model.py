from typing import ClassVar, override

import torch
from transformers import CLIPModel, MetaClip2Model, PreTrainedTokenizerBase

from ...joint_space import JointSpace
from ...score_activation import ScoreActivation
from ..model_io import TextModelInput
from ..text_model import TextModel


class ClipTextModel(TextModel):
    """
    The text side of CLIP with its projection into the joint space, as ``CLIPModel.get_text_features``.

    The padding is masked, and scores are a softmax over the texts, as CLIP was trained.
    """

    INPUTS: ClassVar[tuple[TextModelInput, ...]] = (TextModelInput.INPUT_IDS, TextModelInput.ATTENTION_MASK)
    IS_LOWERCASED: ClassVar[bool] = False

    def __init__(self, model: CLIPModel | MetaClip2Model, tokenizer: PreTrainedTokenizerBase) -> None:
        """
        Parameters
        ----------
        model : CLIPModel | MetaClip2Model
            Loaded dual encoder, of which only the text side is kept.
        tokenizer : PreTrainedTokenizerBase
            Tokenizer of the checkpoint.
        """
        super().__init__(
            tokenizer,
            token_limit=int(model.text_model.config.max_position_embeddings),
            joint_space=JointSpace(
                logit_scale=float(model.logit_scale.exp().item()),
                logit_bias=0.0,
                score_activation=ScoreActivation.SOFTMAX,
            ),
        )
        self._text_model: torch.nn.Module = model.text_model
        self._projection: torch.nn.Module = model.text_projection

    @override
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Embed tokens and their padding mask, each of shape (S, L), as unnormalized vectors of shape (S, E).
        """
        embeddings: torch.Tensor = self._projection(
            self._text_model(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        )
        return embeddings
