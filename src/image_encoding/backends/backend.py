from enum import StrEnum

from .clip import ClipParameters
from .clip_reid import ClipReidParameters
from .convolutional import ConvolutionalParameters
from .osnet_ain import OsnetAinParameters
from .parameters import EncoderParameters
from .siglip import SiglipParameters
from .vision_transformer import VisionTransformerParameters


class EncoderBackend(StrEnum):
    """
    Model implementations ``EncoderSettings`` chooses from, one per folder under ``backends``.

    Models that run through the same code and differ only by checkpoint are one backend.

    Attributes
    ----------
    CONVOLUTIONAL : str
        ResNet (He et al., 2015), ConvNeXt (Liu et al., 2022) and ConvNeXt V2 (Woo et al., 2023).
    VISION_TRANSFORMER : str
        ViT (Dosovitskiy et al., 2020), DINOv2 (Oquab et al., 2023) with or without register tokens (Darcet et al.,
        2023), and DINOv3 (Siméoni et al., 2025).
    CLIP : str
        CLIP (Radford et al., 2021) and MetaCLIP 2 (Xu et al., 2025), with a text model in a joint space scored by
        softmax.
    SIGLIP : str
        SigLIP (Zhai et al., 2023) and SigLIP 2 (Tschannen et al., 2025), NaFlex included, with a text model in a joint
        space scored by sigmoid.
    OSNET_AIN : str
        OSNet-AIN (Zhou et al., TPAMI 2021), a light CNN for person re-identification across domains.
    CLIP_REID : str
        CLIP-ReID (Li et al., AAAI 2023), the CLIP ViT-B/16 image encoder fine-tuned for person re-identification.
    """

    CONVOLUTIONAL = "convolutional"
    VISION_TRANSFORMER = "vision_transformer"
    CLIP = "clip"
    SIGLIP = "siglip"
    OSNET_AIN = "osnet_ain"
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
            case EncoderBackend.CONVOLUTIONAL:
                return ConvolutionalParameters
            case EncoderBackend.VISION_TRANSFORMER:
                return VisionTransformerParameters
            case EncoderBackend.CLIP:
                return ClipParameters
            case EncoderBackend.SIGLIP:
                return SiglipParameters
            case EncoderBackend.OSNET_AIN:
                return OsnetAinParameters
            case EncoderBackend.CLIP_REID:
                return ClipReidParameters
