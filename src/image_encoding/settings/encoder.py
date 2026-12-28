from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ..backends import EncoderBackend
from .features import FeatureSettings


@dataclass(frozen=True, kw_only=True)
class EncoderSettings:
    """
    Everything ``EncoderLoader`` needs to load and run an encoder: the ``encoder`` section of a configuration.

    Attributes
    ----------
    backend : EncoderBackend
        Model series, written by value.
    weights : WeightsSettings
        Which weights to load: those the backend pins, or others in a form it takes, a ``transformers`` checkpoint or,
        for the person re-identification backends, a local ``.pth`` file. With ``execution.runtime`` ``ONNX`` or
        ``TRITON``, ``name`` is a directory written by ``EncoderExporter`` and ``license`` that of the weights the
        export was made from.
    features : FeatureSettings
        Which features to return, baked into the image encoder.
    is_box_shown_whole : bool
        Whether ``encode_boxes`` and ``encode_box_tensors`` fit a box, with margins, into the center of an image where
        the preprocessing of the checkpoint keeps only that, as for CLIP, DINOv2, ResNet and ConvNeXt. If False, the
        ends of a long box are cut off, as those of an image are.
    execution : RuntimeSettings
        How the encoder runs, whatever the model: device, precision, images per forward pass, and PyTorch, ONNX Runtime
        or Triton.
    """

    backend: EncoderBackend
    weights: WeightsSettings
    features: FeatureSettings = field(default_factory=FeatureSettings)
    is_box_shown_whole: bool = True
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)
