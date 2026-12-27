"""
Images to global and local features, from the last or any intermediate layer, with CNNs, Vision Transformers, CLIP,
SigLIP and person re-identification models, and texts into the joint space of CLIP and SigLIP.
"""

from .backends import EncoderBackend
from .encoder_loader import EncoderLoader
from .export import EncoderExporter
from .image_encoder import ImageEncoder
from .presets import ENCODER_PRESETS
from .results import (
    ClassTokenFeatures,
    CnnFeatures,
    GlobalOnlyFeatures,
    ImageFeatures,
    LayerFeatures,
    PatchTokenFeatures,
)
from .settings import EncoderSettings, FeatureSettings, WeightsSettings
from .text_encoder import TextEncoder

__all__ = [
    "ENCODER_PRESETS",
    "ClassTokenFeatures",
    "CnnFeatures",
    "EncoderBackend",
    "EncoderExporter",
    "EncoderLoader",
    "EncoderSettings",
    "FeatureSettings",
    "GlobalOnlyFeatures",
    "ImageEncoder",
    "ImageFeatures",
    "LayerFeatures",
    "PatchTokenFeatures",
    "TextEncoder",
    "WeightsSettings",
]
