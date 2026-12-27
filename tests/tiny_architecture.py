from enum import StrEnum

from image_encoding import EncoderBackend


class TinyArchitecture(StrEnum):
    """
    Architectures of ``transformers`` the tests build tiny models of, by ``model_type``.
    """

    RESNET = "resnet"
    CONVNEXT = "convnext"
    CONVNEXT_V2 = "convnextv2"
    VIT = "vit"
    DINOV2 = "dinov2"
    DINOV2_WITH_REGISTERS = "dinov2_with_registers"
    DINOV3 = "dinov3_vit"
    CLIP = "clip"
    METACLIP_2 = "metaclip_2"
    SIGLIP = "siglip"
    SIGLIP_2_NAFLEX = "siglip2"

    @property
    def backend(self) -> EncoderBackend:
        """
        Backend running the architecture.
        """
        match self:
            case TinyArchitecture.RESNET:
                return EncoderBackend.RESNET
            case TinyArchitecture.CONVNEXT | TinyArchitecture.CONVNEXT_V2:
                return EncoderBackend.CONVNEXT
            case TinyArchitecture.VIT:
                return EncoderBackend.VIT
            case TinyArchitecture.DINOV2 | TinyArchitecture.DINOV2_WITH_REGISTERS | TinyArchitecture.DINOV3:
                return EncoderBackend.DINO
            case TinyArchitecture.CLIP | TinyArchitecture.METACLIP_2:
                return EncoderBackend.CLIP
            case TinyArchitecture.SIGLIP | TinyArchitecture.SIGLIP_2_NAFLEX:
                return EncoderBackend.SIGLIP

    @property
    def is_joint(self) -> bool:
        """
        Whether the architecture has a text model.
        """
        return self.backend.checkpoint_loader.IS_JOINT_SPACE_INCLUDED

    @property
    def is_grid_shared(self) -> bool:
        """
        Whether every image has the same grid of local features.
        """
        return self is not TinyArchitecture.SIGLIP_2_NAFLEX

    @property
    def register_count(self) -> int:
        """
        Register tokens after the class token.
        """
        return 2 if self in (TinyArchitecture.DINOV2_WITH_REGISTERS, TinyArchitecture.DINOV3) else 0
