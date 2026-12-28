from inference_engine import RuntimeKind, TorchDevicePlacement
from license_kit import LicenseExpression
from model_downloader import ModelDownloader

from .export import EncoderExportLoader
from .image_encoder import ImageEncoder
from .loading import CheckpointLoader
from .settings import EncoderSettings


class EncoderLoader:
    """
    Loads the encoder of its settings: a checkpoint run by PyTorch, or an export run by ONNX Runtime or Triton.
    """

    @staticmethod
    def load(settings: EncoderSettings, model_downloader: ModelDownloader | None = None) -> ImageEncoder:
        """
        Load an encoder.

        The intended use is checked first, before anything is downloaded, against the licensing of the weights: their
        license combined with the terms of their training datasets for pinned weights, ``weights.license`` or else
        ``license_kit.UNDECLARED_LICENSE`` for any other. For an export, the use is checked for the weights it was
        made from.

        Parameters
        ----------
        settings : EncoderSettings
            Backend, weights, features and how the encoder runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings (token source, cache directory, offline mode) and use policy; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ImageEncoder
            Loaded encoder.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use with a permission the use policy accepts.
        ValueError
            If the settings have an option the backend would have to ignore or a precision the CPU does not support, the
            weights have an architecture the backend does not run, or an export was made with other settings.
        RuntimeError
            If the requested device, or its bfloat16, is not available.
        IndexError
            If ``features`` requests a layer the model does not have.
        OSError
            If the weights cannot be found.
        """
        downloader: ModelDownloader = ModelDownloader() if model_downloader is None else model_downloader
        checkpoint_loader: type[CheckpointLoader] = settings.backend.checkpoint_loader
        checkpoint_loader.check(settings.features)
        match settings.execution.runtime:
            case RuntimeKind.PYTORCH:
                license: LicenseExpression = downloader.check_use(checkpoint_loader.WEIGHTS, settings.weights)
                # Refuses a device or precision this machine lacks, before the weights are downloaded.
                TorchDevicePlacement(settings.execution.device, settings.execution.precision)
                image_model, image_processor, text_model = checkpoint_loader.load(
                    settings.weights, settings.features, downloader
                )
                return ImageEncoder.from_models(settings, image_model, image_processor, text_model, license)
            case RuntimeKind.ONNX | RuntimeKind.TRITON:
                return EncoderExportLoader.load(settings, downloader)
