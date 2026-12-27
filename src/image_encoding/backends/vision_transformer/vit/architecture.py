from enum import StrEnum


class VitArchitecture(StrEnum):
    """
    Models of ``transformers`` this backend loads, by the ``model_type`` of their configuration.

    Attributes
    ----------
    VIT : str
        ViT, supervised.
    """

    VIT = "vit"
