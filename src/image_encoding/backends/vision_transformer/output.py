from dataclasses import dataclass

import torch

from ...model_interfaces.image import ImageModelOutput


@dataclass(frozen=True, eq=False)
class TokenModelOutput(ImageModelOutput):
    """
    What one forward pass of a Vision Transformer yields, which may embed images into a joint space with texts too.

    Attributes
    ----------
    embedding : torch.Tensor | None
        Image embeddings in the joint image-text space, shape (B, E), unnormalized; None for models without one.
    """

    embedding: torch.Tensor | None
