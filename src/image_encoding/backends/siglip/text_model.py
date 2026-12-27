from typing import ClassVar, override

import torch
from transformers import PreTrainedTokenizerBase, Siglip2Model, SiglipModel

from ...joint_space import JointSpace
from ...score_activation import ScoreActivation
from ..model_io import TextModelInput
from ..text_model import TextModel


class SiglipTextModel(TextModel):
    """
    The text side of SigLIP or SigLIP 2, whose head projects into the joint space, as
    ``SiglipModel.get_text_features``.

    Texts are lowercased and the padding is read unmasked; scores are an independent sigmoid per image-text pair, as
    SigLIP was trained.
    """

    INPUTS: ClassVar[tuple[TextModelInput, ...]] = (TextModelInput.INPUT_IDS,)
    IS_LOWERCASED: ClassVar[bool] = True

    def __init__(self, model: SiglipModel | Siglip2Model, tokenizer: PreTrainedTokenizerBase) -> None:
        """
        Parameters
        ----------
        model : SiglipModel | Siglip2Model
            Loaded dual encoder, of which only the text side is kept.
        tokenizer : PreTrainedTokenizerBase
            Tokenizer of the checkpoint.
        """
        super().__init__(
            tokenizer,
            token_limit=int(model.text_model.config.max_position_embeddings),
            joint_space=JointSpace(
                logit_scale=float(model.logit_scale.exp().item()),
                logit_bias=float(model.logit_bias.item()),
                score_activation=ScoreActivation.SIGMOID,
            ),
        )
        self._text_model: torch.nn.Module = model.text_model

    @override
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Embed tokens of shape (S, L) as unnormalized vectors of shape (S, E).
        """
        embeddings: torch.Tensor = self._text_model(input_ids=input_ids).pooler_output
        return embeddings
