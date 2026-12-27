import numpy as np
import pytest
from array_type import Float32Array

from image_encoding import JointSpace, ScoreActivation


def test_logits_scale_cosine_similarities() -> None:
    space: JointSpace = JointSpace(logit_scale=10.0, logit_bias=-1.0, score_activation=ScoreActivation.SIGMOID)
    images: Float32Array = np.array([[2.0, 0.0]], dtype=np.float32)
    texts: Float32Array = np.array([[1.0, 0.0], [0.0, 3.0]], dtype=np.float32)
    np.testing.assert_allclose(space.similarities(images, texts), [[1.0, 0.0]], atol=1e-6)
    np.testing.assert_allclose(space.logits(images, texts), [[9.0, -1.0]], atol=1e-5)
    np.testing.assert_allclose(space.scores(images, texts), 1 / (1 + np.exp(-np.array([[9.0, -1.0]]))), atol=1e-5)


def test_softmax_scores_sum_to_one() -> None:
    space: JointSpace = JointSpace(logit_scale=100.0, logit_bias=0.0, score_activation=ScoreActivation.SOFTMAX)
    rng: np.random.Generator = np.random.default_rng(0)
    scores: Float32Array = space.scores(
        rng.normal(size=(3, 4)).astype(np.float32), rng.normal(size=(5, 4)).astype(np.float32)
    )
    np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-5)


def test_refuses_mismatched_dimensions() -> None:
    space: JointSpace = JointSpace(logit_scale=1.0, logit_bias=0.0, score_activation=ScoreActivation.SOFTMAX)
    with pytest.raises(ValueError):
        space.logits(np.zeros((1, 2), dtype=np.float32), np.zeros((1, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        JointSpace(logit_scale=0.0, logit_bias=0.0, score_activation=ScoreActivation.SOFTMAX)
