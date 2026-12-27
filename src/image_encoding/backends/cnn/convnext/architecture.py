from enum import StrEnum


class ConvnextArchitecture(StrEnum):
    """
    Models of ``transformers`` this backend loads, by the ``model_type`` of their configuration.

    Attributes
    ----------
    CONVNEXT : str
        ConvNeXt; the head is the average of the last feature map after a layer norm.
    CONVNEXT_V2 : str
        ConvNeXt V2; the head of ConvNeXt.
    """

    CONVNEXT = "convnext"
    CONVNEXT_V2 = "convnextv2"
