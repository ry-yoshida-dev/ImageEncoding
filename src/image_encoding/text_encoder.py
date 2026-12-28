from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import ClassVar, cast

import torch
from array_type import Float32Array
from inference_engine import ModelRuntime, TorchDevicePlacement, TorchModelRuntime
from transformers import BatchEncoding, PreTrainedTokenizerBase

from .loading import TextModel


@dataclass(frozen=True, eq=False, kw_only=True)
class TextEncoder:
    """
    Embeds texts into the joint image-text space of a CLIP or SigLIP checkpoint, on any runtime, where they compare
    with the ``global_feature`` of ``ImageFeatures`` by cosine similarity.

    Texts are tokenized as the model was trained and padded to its full text positions.

    Attributes
    ----------
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the checkpoint.
    model : ModelRuntime
        Model from tokenizer arrays to unnormalized embeddings.
    logit_scale : float
        Learned factor of cosine similarities between images and texts, already exponentiated.
    logit_bias : float
        Learned offset of the scaled similarities; ``0.0`` for CLIP.
    token_limit : int
        Text positions of the model, which every text is padded to: the most tokens of a text, special tokens included.
    is_lowercased : bool
        Whether the model was trained on lowercased texts.
    """

    # A tokenizer keeps the padding and truncation of its last call as state, which calls of other threads would change
    # before it is read. One lock serves all encoders, since a lock of their own would keep them from being pickled.
    _TOKENIZER_LOCK: ClassVar[Lock] = Lock()

    tokenizer: PreTrainedTokenizerBase
    model: ModelRuntime
    logit_scale: float
    logit_bias: float
    token_limit: int
    is_lowercased: bool

    @classmethod
    def from_model(cls, model: TextModel, placement: TorchDevicePlacement) -> "TextEncoder":
        """
        Run a loaded text model with PyTorch.

        Parameters
        ----------
        model : TextModel
            Text model of the checkpoint, moved in place.
        placement : TorchDevicePlacement
            Device and precision to run on.

        Returns
        -------
        TextEncoder
            Encoder of the model.
        """
        return cls(
            tokenizer=model.tokenizer,
            model=TorchModelRuntime(model, placement, model.INPUT_NAMES, [TextModel.OUTPUT_NAME]),
            logit_scale=model.logit_scale,
            logit_bias=model.logit_bias,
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
        TypeError
            If ``texts`` is one string, whose characters would be embedded one by one.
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
        Embed texts into a float32 tensor left on the device of the model.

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
        TypeError
            If ``texts`` is one string, whose characters would be embedded one by one.
        ValueError
            If ``texts`` is empty, ``batch_size`` is not positive, or a text is too long and not truncated.
        """
        if isinstance(texts, str):
            raise TypeError(f"texts must be a sequence of strings. got the string {texts!r}")
        if not texts:
            raise ValueError("texts must not be empty.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {batch_size}")
        prepared: list[str] = [text.lower() for text in texts] if self.is_lowercased else list(texts)
        if not is_truncated:
            self._check_lengths(prepared, texts)
        embeddings: torch.Tensor = torch.cat(
            [self._encode_batch(prepared[start : start + batch_size]) for start in range(0, len(prepared), batch_size)]
        )
        return torch.nn.functional.normalize(embeddings, dim=-1) if is_l2_normalized else embeddings

    def _check_lengths(self, prepared: list[str], texts: Sequence[str]) -> None:
        with self._TOKENIZER_LOCK:
            encoding: BatchEncoding = self.tokenizer(prepared)
        token_ids: list[list[int]] = cast(list[list[int]], encoding["input_ids"])
        lengths: list[int] = [len(ids) for ids in token_ids]
        longest: int = max(range(len(texts)), key=lengths.__getitem__)
        if lengths[longest] > self.token_limit:
            raise ValueError(
                f"texts must fit in {self.token_limit} tokens. got {lengths[longest]} tokens for {texts[longest]!r}"
            )

    def _encode_batch(self, texts: list[str]) -> torch.Tensor:
        with self._TOKENIZER_LOCK:
            encoding: BatchEncoding = self.tokenizer(
                texts, padding="max_length", max_length=self.token_limit, truncation=True, return_tensors="pt"
            )
        outputs: dict[str, torch.Tensor] = self.model.run_tensors(
            self.model.select_inputs(cast(Mapping[str, torch.Tensor], encoding))
        )
        return outputs[TextModel.OUTPUT_NAME].float()
