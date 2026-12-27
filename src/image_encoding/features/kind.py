from enum import StrEnum


class FeatureKind(StrEnum):
    """
    What one output of an encoder holds.

    Attributes
    ----------
    GLOBAL_FEATURE : str
        One vector per image, shape (B, D).
    LOCAL_FEATURE : str
        One vector per location of the image grid, channel first, shape (B, D, h, w).
    EMBEDDING : str
        One vector per image, or per text, in the joint image-text space, shape (B, E). It is not named ``embedding``
        in exported models because PyTorch gives that name to values of its own when it exports to ONNX.
    """

    GLOBAL_FEATURE = "global_feature"
    LOCAL_FEATURE = "local_feature"
    EMBEDDING = "joint_embedding"
