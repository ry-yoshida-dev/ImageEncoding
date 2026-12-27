from enum import StrEnum


class ResnetArchitecture(StrEnum):
    """
    Models of ``transformers`` this backend loads, by the ``model_type`` of their configuration.

    Attributes
    ----------
    RESNET : str
        ResNet; the head is the average of the last feature map.
    """

    RESNET = "resnet"
