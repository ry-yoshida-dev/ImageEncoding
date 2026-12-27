import numpy as np
import torch
from array_type import Float32Array


def assert_close(
    actual: Float32Array | torch.Tensor | None, expected: Float32Array | torch.Tensor | None, tolerance: float = 1e-5
) -> None:
    """
    Require two arrays of the same shape and of values at most ``tolerance`` apart.
    """
    assert actual is not None and expected is not None
    assert actual.shape == expected.shape
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), rtol=0.0, atol=tolerance)
