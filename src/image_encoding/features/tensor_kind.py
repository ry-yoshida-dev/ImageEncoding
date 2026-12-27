from enum import StrEnum


class TensorKind(StrEnum):
    """
    What a tensor returned by an image model holds.

    Attributes
    ----------
    FEATURE_MAP : str
        Feature map of a CNN layer, channel first, shape (B, C, h, w).
    CLASS_TOKEN : str
        Class token of a Vision Transformer layer, shape (B, D).
    PATCH_TOKENS : str
        Patch tokens of a Vision Transformer layer on the patch grid, channel last, shape (B, h, w, D), so that every
        runtime tells the grid.
    GLOBAL_FEATURE : str
        Vector the model pools itself, shape (B, D): its own head, the average of patch
        tokens without a class token, or a vector scaled to unit length.
    EMBEDDING : str
        One vector per image, or per text, in the joint image-text space, shape (B, E). It is not named ``embedding``
        in exported models because PyTorch gives that name to values of its own when it exports to ONNX.
    """

    FEATURE_MAP = "feature_map"
    CLASS_TOKEN = "class_token"
    PATCH_TOKENS = "patch_tokens"
    GLOBAL_FEATURE = "global_feature"
    EMBEDDING = "joint_embedding"
