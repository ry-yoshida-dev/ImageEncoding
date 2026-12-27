from enum import StrEnum


class VisionTransformerArchitecture(StrEnum):
    """
    Vision Transformers of ``transformers`` this backend loads, by the ``model_type`` of their configuration.

    Attributes
    ----------
    VIT : str
        ViT, supervised.
    DINOV2 : str
        DINOv2, self-supervised.
    DINOV2_WITH_REGISTERS : str
        DINOv2 with register tokens after the class token.
    DINOV3 : str
        DINOv3, with register tokens after the class token.
    """

    VIT = "vit"
    DINOV2 = "dinov2"
    DINOV2_WITH_REGISTERS = "dinov2_with_registers"
    DINOV3 = "dinov3_vit"
