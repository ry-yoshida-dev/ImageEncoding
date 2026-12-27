from pathlib import Path

from inference_engine import OnnxCheckpointExporter, OnnxExportSettings
from model_downloader import ModelDownloader

from ..backends import LoadedModels
from ..settings import EncoderSettings
from .manifest import ImageEncoderManifest
from .source import EncoderExportSource


class EncoderExporter:
    """
    Exports the graphs of a checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

    The image graph is ``FeatureExtractor``, the module PyTorch runs, with the features of the settings baked in; a
    joint image-text checkpoint gets a text graph too. The image processor, the tokenizer and the manifests are saved in
    the export directory, which the settings then name as ``weights`` with ``runtime`` ``ONNX`` or ``TRITON``.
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
            Backend, weights and features; ``device`` and ``precision`` are ignored, the graphs are float32.
        directory : Path
            Directory to write; created when missing.
        export_settings : OnnxExportSettings | None
            Runtime, Triton models and operator set of the graphs; None writes files for ONNX Runtime.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and the use policy checked before anything is downloaded; None takes
            ``ModelDownloader()``, which checks no use.

        Returns
        -------
        ImageEncoderManifest
            Manifest of the image graph, saved in ``directory``.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        ValueError
            If ``settings.runtime`` is not ``PYTORCH``, the weights have an architecture the backend does not run, or
            every image has its own patch grid, as in SigLIP 2 NaFlex, whose position embeddings cannot be traced.
        """
        settings.check_exportable()
        models: LoadedModels = settings.backend_parameters.load(
            settings.weights,
            settings.weights_license,
            ModelDownloader() if model_downloader is None else model_downloader,
        )
        if not models.image_model.IS_GRID_SHARED:
            raise ValueError(f"{settings.weights} gives every image its own patch grid and cannot be exported to ONNX.")
        exporter: OnnxCheckpointExporter = (
            OnnxExportSettings() if export_settings is None else export_settings
        ).exporter(directory, settings.weights)
        return exporter.export_checkpoint(EncoderExportSource(settings, models))
