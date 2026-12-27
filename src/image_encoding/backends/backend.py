from enum import StrEnum

from .cnn import ConvnextParameters, OsnetAinParameters, ResnetParameters
from .parameters import EncoderParameters
from .vision_transformer import ClipParameters, ClipReidParameters, DinoParameters, SiglipParameters, VitParameters


class EncoderBackend(StrEnum):
    """
    Model series ``EncoderSettings`` chooses from, one per folder under ``backends/cnn`` and
    ``backends/vision_transformer``.

    Attributes
    ----------
    RESNET : str
        ResNet (He et al., 2015).
    CONVNEXT : str
        ConvNeXt (Liu et al., 2022) and ConvNeXt V2 (Woo et al., 2023).
    OSNET_AIN : str
        OSNet-AIN (Zhou et al., TPAMI 2021), a light CNN for person re-identification across domains.
    VIT : str
        ViT (Dosovitskiy et al., 2020).
    DINO : str
        DINOv2 (Oquab et al., 2023) with or without register tokens (Darcet et al., 2023), and DINOv3 (Siméoni et al.,
        2025).
    CLIP : str
        CLIP (Radford et al., 2021) and MetaCLIP 2 (Xu et al., 2025), with a text model in a joint space scored by
        softmax.
    SIGLIP : str
        SigLIP (Zhai et al., 2023) and SigLIP 2 (Tschannen et al., 2025), NaFlex included, with a text model in a joint
        space scored by sigmoid.
    CLIP_REID : str
        CLIP-ReID (Li et al., AAAI 2023), the CLIP ViT-B/16 image encoder fine-tuned for person re-identification.
    """

    RESNET = "resnet"
    CONVNEXT = "convnext"
    OSNET_AIN = "osnet_ain"
    VIT = "vit"
    DINO = "dino"
    CLIP = "clip"
    SIGLIP = "siglip"
    CLIP_REID = "clip_reid"

    @property
    def parameters_type(self) -> type[EncoderParameters]:
        """
        Parameter dataclass of the backend, which the ``parameters`` section of the settings builds.

        Returns
        -------
        type[EncoderParameters]
            The dataclass in the folder of the backend.
        """
        match self:
            case EncoderBackend.RESNET:
                return ResnetParameters
            case EncoderBackend.CONVNEXT:
                return ConvnextParameters
            case EncoderBackend.OSNET_AIN:
                return OsnetAinParameters
            case EncoderBackend.VIT:
                return VitParameters
            case EncoderBackend.DINO:
                return DinoParameters
            case EncoderBackend.CLIP:
                return ClipParameters
            case EncoderBackend.SIGLIP:
                return SiglipParameters
            case EncoderBackend.CLIP_REID:
                return ClipReidParameters
