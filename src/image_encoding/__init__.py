"""
Images to global and local features, from the last or any intermediate layer, with CNNs, Vision Transformers, CLIP,
SigLIP and person re-identification models, and texts into the joint space of CLIP and SigLIP.
"""

from .backends import EncoderBackend, EncoderParameters
from .backends.clip import ClipEmbeddingPooling, ClipParameters
from .backends.clip_reid import ClipReidParameters
from .backends.convolutional import ConvolutionalParameters
from .backends.osnet_ain import OsnetAinParameters
from .backends.siglip import SiglipEmbeddingPooling, SiglipParameters
from .backends.vision_transformer import VisionTransformerParameters
from .encoder import ImageEncoder
from .exports import EncoderExporter
from .features import FeatureExtraction, FeatureKind, FeatureOutput, GlobalPooling, ImageFeatures, LayerFeatures
from .joint_space import JointSpace
from .presets import ENCODER_PRESETS
from .score_activation import ScoreActivation
from .settings import EncoderSettings
from .text_encoder import TextEncoder

__all__ = [
    "ENCODER_PRESETS",
    "ClipEmbeddingPooling",
    "ClipParameters",
    "ClipReidParameters",
    "ConvolutionalParameters",
    "EncoderExporter",
    "EncoderBackend",
    "EncoderParameters",
    "EncoderSettings",
    "FeatureExtraction",
    "FeatureKind",
    "FeatureOutput",
    "GlobalPooling",
    "ImageEncoder",
    "ImageFeatures",
    "JointSpace",
    "LayerFeatures",
    "OsnetAinParameters",
    "ScoreActivation",
    "SiglipEmbeddingPooling",
    "SiglipParameters",
    "TextEncoder",
    "VisionTransformerParameters",
]
