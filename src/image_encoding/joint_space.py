from dataclasses import dataclass

import numpy as np
from array_type import Float32Array

from .score_activation import ScoreActivation


@dataclass(frozen=True)
class JointSpace:
    """
    The joint image-text space of a CLIP or SigLIP checkpoint: how cosine similarities become logits and scores.

    Attributes
    ----------
    logit_scale : float
        Learned temperature multiplying cosine similarities, already exponentiated.
    logit_bias : float
        Learned offset added to the scaled similarities; ``0.0`` for CLIP.
    score_activation : ScoreActivation
        How logits become scores, as the model was trained.

    Raises
    ------
    ValueError
        If ``logit_scale`` is not positive.
    """

    logit_scale: float
    logit_bias: float
    score_activation: ScoreActivation

    def __post_init__(self) -> None:
        if self.logit_scale <= 0.0:
            raise ValueError(f"logit_scale must be positive. got {self.logit_scale}")

    def similarities(self, image_embeddings: Float32Array, text_embeddings: Float32Array) -> Float32Array:
        """
        Cosine similarities between images and texts.

        Parameters
        ----------
        image_embeddings : Float32Array
            Image embeddings, normalized or not, shape (B, E).
        text_embeddings : Float32Array
            Text embeddings, normalized or not, shape (S, E).

        Returns
        -------
        Float32Array
            Cosine similarities, shape (B, S).

        Raises
        ------
        ValueError
            If the embeddings are not 2-D or differ in dimension.
        """
        if image_embeddings.ndim != 2 or text_embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2-D. got {image_embeddings.shape} and {text_embeddings.shape}")
        if image_embeddings.shape[1] != text_embeddings.shape[1]:
            raise ValueError(
                f"embeddings must share a dimension. got {image_embeddings.shape[1]} and {text_embeddings.shape[1]}"
            )
        images: Float32Array = self._normalize(image_embeddings)
        texts: Float32Array = self._normalize(text_embeddings)
        return (images @ texts.T).astype(np.float32)

    def logits(self, image_embeddings: Float32Array, text_embeddings: Float32Array) -> Float32Array:
        """
        Logits between images and texts, as the model computes them.

        Parameters
        ----------
        image_embeddings : Float32Array
            Image embeddings, shape (B, E).
        text_embeddings : Float32Array
            Text embeddings, shape (S, E).

        Returns
        -------
        Float32Array
            ``logit_scale * cosine + logit_bias``, shape (B, S).
        """
        similarities: Float32Array = self.similarities(image_embeddings, text_embeddings)
        return (similarities * np.float32(self.logit_scale) + np.float32(self.logit_bias)).astype(np.float32)

    def scores(self, image_embeddings: Float32Array, text_embeddings: Float32Array) -> Float32Array:
        """
        Scores between images and texts, by the activation the model was trained with.

        Parameters
        ----------
        image_embeddings : Float32Array
            Image embeddings, shape (B, E).
        text_embeddings : Float32Array
            Text embeddings, shape (S, E).

        Returns
        -------
        Float32Array
            Softmax over the texts of each image, or a sigmoid per pair, shape (B, S).
        """
        logits: Float32Array = self.logits(image_embeddings, text_embeddings)
        match self.score_activation:
            case ScoreActivation.SOFTMAX:
                shifted: Float32Array = logits - logits.max(axis=1, keepdims=True)
                exponentials: Float32Array = np.exp(shifted)
                return (exponentials / exponentials.sum(axis=1, keepdims=True)).astype(np.float32)
            case ScoreActivation.SIGMOID:
                return (0.5 * (np.tanh(0.5 * logits) + 1.0)).astype(np.float32)

    @staticmethod
    def _normalize(embeddings: Float32Array) -> Float32Array:
        norms: Float32Array = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return (embeddings / np.maximum(norms, np.finfo(np.float32).tiny)).astype(np.float32)
