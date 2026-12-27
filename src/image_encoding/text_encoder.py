from collections.abc import Mapping, Sequence
from typing import cast

import torch
from array_type import Float32Array
from inference_engine import GraphRuntime, TorchGraphRuntime, TorchRuntime
from transformers import BatchEncoding, PreTrainedTokenizerBase

from .backends import TextModel
from .backends.model_io import TextModelInput
from .features import FeatureKind
from .joint_space import JointSpace


class TextEncoder:
    """
    Embeds texts into the joint image-text space of a CLIP or SigLIP checkpoint, on any runtime, where they compare
    with the ``embedding`` of ``ImageFeatures`` through ``joint_space``.

    Texts are tokenized as the model was trained and padded to its full text positions.

    Attributes
    ----------
    joint_space : JointSpace
        Logit scale, logit bias and score activation of the checkpoint.
    token_limit : int
        Most tokens of a text, special tokens included.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        graph: GraphRuntime,
        joint_space: JointSpace,
        *,
        token_limit: int,
        is_lowercased: bool,
    ) -> None:
        """
        Parameters
        ----------
        tokenizer : PreTrainedTokenizerBase
            Tokenizer of the checkpoint.
        graph : GraphRuntime
            Graph from tokenizer arrays to unnormalized embeddings.
        joint_space : JointSpace
            How image and text embeddings compare.
        token_limit : int
            Text positions of the model, which every text is padded to.
        is_lowercased : bool
            Whether the model was trained on lowercased texts.
        """
        self.joint_space: JointSpace = joint_space
        self.token_limit: int = token_limit
        self._tokenizer: PreTrainedTokenizerBase = tokenizer
        self._graph: GraphRuntime = graph
        self._is_lowercased: bool = is_lowercased

    @classmethod
    def from_model(cls, model: TextModel, runtime: TorchRuntime) -> "TextEncoder":
        """
        Run a loaded text model with PyTorch.

        Parameters
        ----------
        model : TextModel
            Text model of the checkpoint, moved in place.
        runtime : TorchRuntime
            Device and precision to run on.

        Returns
        -------
        TextEncoder
            Encoder of the model.
        """
        return cls(
            model.tokenizer,
            TorchGraphRuntime(model, runtime, [name.value for name in model.INPUTS], [FeatureKind.EMBEDDING.value]),
            model.joint_space,
            token_limit=model.token_limit,
            is_lowercased=model.IS_LOWERCASED,
        )

    def encode(
        self,
        texts: Sequence[str],
        *,
        is_l2_normalized: bool = False,
        is_truncated: bool = True,
        batch_size: int = 256,
    ) -> Float32Array:
        """
        Embed texts into a NumPy array.

        Parameters
        ----------
        texts : Sequence[str]
            Texts to embed, such as ``"a photo of a dog"``.
        is_l2_normalized : bool
            Whether embeddings are scaled to unit length.
        is_truncated : bool
            Whether texts longer than ``token_limit`` are cut; otherwise they are refused.
        batch_size : int
            Most texts per forward pass.

        Returns
        -------
        Float32Array
            Text embeddings, shape (S, E), in the order given.

        Raises
        ------
        ValueError
            If ``texts`` is empty, ``batch_size`` is not positive, or a text is too long and not truncated.
        """
        embeddings: Float32Array = (
            self.encode_tensors(
                texts, is_l2_normalized=is_l2_normalized, is_truncated=is_truncated, batch_size=batch_size
            )
            .cpu()
            .numpy()
        )
        return embeddings

    def encode_tensors(
        self,
        texts: Sequence[str],
        *,
        is_l2_normalized: bool = False,
        is_truncated: bool = True,
        batch_size: int = 256,
    ) -> torch.Tensor:
        """
        Embed texts into a float32 tensor left on the device of the graph.

        Parameters
        ----------
        texts : Sequence[str]
            Texts to embed.
        is_l2_normalized : bool
            Whether embeddings are scaled to unit length.
        is_truncated : bool
            Whether texts longer than ``token_limit`` are cut; otherwise they are refused.
        batch_size : int
            Most texts per forward pass.

        Returns
        -------
        torch.Tensor
            Text embeddings, shape (S, E), in the order given.

        Raises
        ------
        ValueError
            If ``texts`` is empty, ``batch_size`` is not positive, or a text is too long and not truncated.
        """
        if not texts:
            raise ValueError("texts must not be empty.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {batch_size}")
        prepared: list[str] = [text.lower() for text in texts] if self._is_lowercased else list(texts)
        if not is_truncated:
            self._check_lengths(prepared, texts)
        embeddings: torch.Tensor = torch.cat(
            [self._encode_batch(prepared[start : start + batch_size]) for start in range(0, len(prepared), batch_size)]
        )
        return torch.nn.functional.normalize(embeddings, dim=-1) if is_l2_normalized else embeddings

    def _check_lengths(self, prepared: list[str], texts: Sequence[str]) -> None:
        encoding: BatchEncoding = self._tokenizer(prepared)
        token_ids: list[list[int]] = cast(list[list[int]], encoding[TextModelInput.INPUT_IDS.value])
        lengths: list[int] = [len(ids) for ids in token_ids]
        longest: int = max(range(len(texts)), key=lengths.__getitem__)
        if lengths[longest] > self.token_limit:
            raise ValueError(
                f"texts must fit in {self.token_limit} tokens. got {lengths[longest]} tokens for {texts[longest]!r}"
            )

    def _encode_batch(self, texts: list[str]) -> torch.Tensor:
        encoding: BatchEncoding = self._tokenizer(
            texts, padding="max_length", max_length=self.token_limit, truncation=True, return_tensors="pt"
        )
        outputs: dict[str, torch.Tensor] = self._graph.run_tensors(
            self._graph.select_inputs(cast(Mapping[str, torch.Tensor], encoding))
        )
        return outputs[FeatureKind.EMBEDDING.value].float()
