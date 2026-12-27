from dataclasses import dataclass

import torch
from array_type import Float32Array


@dataclass(frozen=True, eq=False)
class LayerFeatures[ArrayT: (Float32Array, torch.Tensor)]:
    """
    Features of one intermediate layer, as NumPy arrays or as tensors on a device.

    Attributes
    ----------
    layer : int
        The layer, numbered as the settings request it.
    global_feature : ArrayT
        Pooled features of each image, shape (B, D).
    local_feature : ArrayT | None
        Features at each location of the image grid, channel first, shape (B, D, h, w); None when the settings leave
        local features out.
    """

    layer: int
    global_feature: ArrayT
    local_feature: ArrayT | None
