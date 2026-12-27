from enum import StrEnum


class DinoArchitecture(StrEnum):
    """
    Models of ``transformers`` this backend loads, by the ``model_type`` of their configuration.

    Attributes
    ----------
    DINOV2 : str
        DINOv2.
    DINOV2_WITH_REGISTERS : str
        DINOv2 with register tokens after the class token.
    DINOV3 : str
        DINOv3, with register tokens after the class token.
    """

    DINOV2 = "dinov2"
    DINOV2_WITH_REGISTERS = "dinov2_with_registers"
    DINOV3 = "dinov3_vit"
