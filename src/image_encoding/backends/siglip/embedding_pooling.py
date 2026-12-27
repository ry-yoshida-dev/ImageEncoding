from enum import StrEnum


class SiglipEmbeddingPooling(StrEnum):
    """
    How SigLIP pools the patch tokens of the normalized last layer into the joint image-text space.

    Attributes
    ----------
    ATTENTION : str
        The learned attention pooling head, as SigLIP was trained.
    PATCH_MEAN : str
        The same head with every patch given the same attention, which weighs every region alike.
    """

    ATTENTION = "attention"
    PATCH_MEAN = "patch_mean"
