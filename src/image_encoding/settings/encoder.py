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
    execution : RuntimeSettings
        How the encoder runs, whatever the model: device, precision, images per forward pass, and PyTorch, ONNX Runtime
        or Triton.
    """

    backend: EncoderBackend
    weights: WeightsSettings
    features: FeatureSettings = field(default_factory=FeatureSettings)
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)
