from pathlib import Path

from inference_engine import OnnxExportSettings
from model_downloader import ModelDownloader

from ...loading import CheckpointLoader
from ...settings import EncoderSettings
from ..manifest import ImageEncoderManifest
from .source import EncoderOnnxSource


class EncoderExporter:
    """
    Exports a checkpoint of any backend to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

    The settings then name the export directory as ``weights.name``, with ``execution.runtime`` ``ONNX`` or ``TRITON``.
    """

    def export(
        self,
        settings: EncoderSettings,
        directory: Path,
        export_settings: OnnxExportSettings | None = None,
        *,
        model_downloader: ModelDownloader | None = None,
    ) -> ImageEncoderManifest:
        """
        Export the checkpoint of ``settings``.

        Parameters
        ----------
        settings : EncoderSettings
            Backend, weights and features; ``execution`` is ignored, exported models are float32.
        directory : Path
            Directory to write; created when missing.
        export_settings : OnnxExportSettings | None
            Runtime, Triton models and operator set of the export; None writes files for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ImageEncoderManifest
            Manifest of the image encoder, saved in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If ``settings.execution.runtime`` is not ``PYTORCH``, the settings have an option the backend would have to
            ignore, the weights have an architecture the backend does
            not run, or every image has its own patch grid, as in SigLIP 2 NaFlex.
        """
        settings.execution.check_exportable()
        checkpoint_loader: type[CheckpointLoader] = settings.backend.checkpoint_loader
        checkpoint_loader.check(settings.weights, settings.features)
        image_model, image_processor, text_model = checkpoint_loader.load(
            settings.weights, settings.features, ModelDownloader() if model_downloader is None else model_downloader
        )
        source: EncoderOnnxSource = EncoderOnnxSource(
            settings=settings, image_model=image_model, image_processor=image_processor, text_model=text_model
        )
        targets: OnnxExportSettings = OnnxExportSettings() if export_settings is None else export_settings
        return targets.exporter(directory, settings.weights.name).export_checkpoint(source)
