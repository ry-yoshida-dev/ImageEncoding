from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..loading import CheckpointLoader


class EncoderBackend(StrEnum):
    """
    Model series ``EncoderSettings`` chooses from, one per folder under ``backends/cnn`` and
    ``backends/vit``.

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
    def checkpoint_loader(self) -> "type[CheckpointLoader]":
        """
        What loads the checkpoints of the backend, importing the models of this backend only.

        Returns
        -------
        type[CheckpointLoader]
            The class in the folder of the backend.
        """
        match self:
            case EncoderBackend.RESNET:
                from .cnn.resnet import ResnetCheckpointLoader

                return ResnetCheckpointLoader
            case EncoderBackend.CONVNEXT:
                from .cnn.convnext import ConvnextCheckpointLoader

                return ConvnextCheckpointLoader
            case EncoderBackend.OSNET_AIN:
                from .cnn.osnet_ain import OsnetAinCheckpointLoader

                return OsnetAinCheckpointLoader
            case EncoderBackend.VIT:
                from .vit.vision_transformer import VitCheckpointLoader

                return VitCheckpointLoader
            case EncoderBackend.DINO:
                from .vit.dino import DinoCheckpointLoader

                return DinoCheckpointLoader
            case EncoderBackend.CLIP:
                from .vit.clip import ClipCheckpointLoader

                return ClipCheckpointLoader
            case EncoderBackend.SIGLIP:
                from .vit.siglip import SiglipCheckpointLoader

                return SiglipCheckpointLoader
            case EncoderBackend.CLIP_REID:
                from .vit.clip_reid import ClipReidCheckpointLoader

                return ClipReidCheckpointLoader
