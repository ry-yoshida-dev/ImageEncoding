from enum import StrEnum


class ClipEmbeddingPooling(StrEnum):
    """
    Which tokens of the normalized last layer CLIP projects into the joint image-text space.

    Attributes
    ----------
    CLASS_TOKEN : str
        The class token, as CLIP was trained.
    PATCH_MEAN : str
        The mean of the patch tokens, which weighs every region alike.
    """

    CLASS_TOKEN = "class_token"
    PATCH_MEAN = "patch_mean"
