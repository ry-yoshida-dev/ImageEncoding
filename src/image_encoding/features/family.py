from enum import StrEnum


class ModelFamily(StrEnum):
    """
    Families of image models, whose layers hold different arrays.

    Attributes
    ----------
    CNN : str
        A layer is a feature map.
    VISION_TRANSFORMER : str
        A layer is a sequence of patch tokens, with a class token in most models.
    """

    CNN = "cnn"
    VISION_TRANSFORMER = "vision_transformer"
