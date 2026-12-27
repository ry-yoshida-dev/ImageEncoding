from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from dataclass_initializer import DataclassInitializer
from inference_engine import RuntimeKind, RuntimeSettings
from license_kit import License
from model_downloader import ModelDownloader

from .backends import EncoderBackend, EncoderParameters
from .features import FeatureExtraction, FeatureLayout

if TYPE_CHECKING:
    from .encoder import ImageEncoder


@dataclass(frozen=True, kw_only=True)
class EncoderSettings(RuntimeSettings):
    """
    Everything needed to load and run an encoder: the ``encoder`` section of a configuration.

    ``backend`` chooses the implementation and ``parameters`` holds what only that backend needs; they build its
    parameter dataclass, and two settings are equal when those are. Every other field means the same for every backend.
    ``device``, ``precision``, ``runtime``, ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are the fields of
    ``RuntimeSettings``.

    Attributes
    ----------
    backend : EncoderBackend
        Model implementation, written by value.
    parameters : dict[str, object | None]
        Fields of the backend's parameter dataclass, as the section writes them; missing ones take their defaults.
    weights : str
        Name or repository id of weights the backend pins (``backend.parameters_type.WEIGHTS``), or other weights in a
        form the backend takes, such as a Hub repository or a local folder; its parameter dataclass says which. With
        ``runtime`` ``ONNX`` or ``TRITON``, a directory written by ``EncoderExporter``.
    weights_license : License | None
        License of weights the backend does not pin, written by its SPDX identifier, e.g. ``Apache-2.0``; None checks
        them as undeclared. For an export, it applies to the weights the export was made from.
    features : FeatureExtraction
        Layers, pooling and normalization of the features, baked into the image encoder.
    batch_size : int
        Most images per forward pass.
    is_resized_on_cpu : bool
        Whether the image processor resizes and normalizes images on the CPU instead of the device of the model. A GPU
        is faster but rounds resized pixels differently, so set it where results must equal those of the CPU.
    backend_parameters : EncoderParameters
        The parameter dataclass built from ``parameters`` and compared in their place; not a field of the section.

    Raises
    ------
    TypeError
        If a parameter has a value of another type.
    ValueError
        If ``weights`` is blank, ``weights_license`` is given for pinned weights, ``batch_size`` is not positive,
        ``features`` pools a class token the backend lacks, a parameter is unknown or invalid, or a field of
        ``RuntimeSettings`` is invalid.
    """

    backend: EncoderBackend
    parameters: dict[str, object | None] = field(default_factory=dict, compare=False)
    weights: str
    weights_license: License | None = None
    features: FeatureExtraction = field(default_factory=FeatureExtraction)
    batch_size: int = 16
    is_resized_on_cpu: bool = False
    backend_parameters: EncoderParameters = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.weights.strip():
            raise ValueError("weights must not be blank.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")
        parameters: EncoderParameters = DataclassInitializer.build(self.backend.parameters_type, self.parameters)
        object.__setattr__(self, "backend_parameters", parameters)
        if self.weights_license is not None and self.weights in parameters.WEIGHTS:
            raise ValueError(f"{self.weights} declares its own licensing; weights_license is for other weights.")
        if self.features.is_class_token_used and not parameters.IS_CLASS_TOKEN_INCLUDED:
            raise ValueError(
                f"{self.backend} layers have no class token; pool by head, mean, max or generalized_mean instead."
            )

    @property
    def feature_layout(self) -> FeatureLayout:
        """
        Arrays the image model returns for these settings, and the result they are arranged in.

        Returns
        -------
        FeatureLayout
            Layout of ``features`` for the family of the backend.
        """
        return self.backend_parameters.layout(self.features)

    def build(self, model_downloader: ModelDownloader | None = None) -> "ImageEncoder":
        """
        Load the encoder of these settings.

        The intended use is checked first, before anything is downloaded, against the licensing of the weights: their
        license combined with the terms of their training datasets for pinned weights, ``weights_license`` or else
        ``license_kit.UNDECLARED_LICENSE`` for any other. For an export, the use is checked for the weights it was
        made from.

        Parameters
        ----------
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings (token source, cache directory, offline mode) and use policy; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ImageEncoder
            Loaded encoder, whose ``use_assessment`` holds the requirements (attribution, notices) the use brings into
            effect when the downloader has a use policy.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        ValueError
            If the weights have an architecture the backend does not run, or an export was made with other settings.
        IndexError
            If ``features`` requests a layer the model does not have.
        OSError
            If the weights cannot be found.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        match self.runtime:
            case RuntimeKind.PYTORCH:
                # Imported here because the encoder is itself built from settings.
                from .encoder import ImageEncoder

                return ImageEncoder.from_models(
                    self,
                    self.backend_parameters.load(self.weights, self.weights_license, downloader, self.features),
                )
            case RuntimeKind.ONNX | RuntimeKind.TRITON:
                from .export import EncoderExportLoader

                return EncoderExportLoader.load(self, downloader)
