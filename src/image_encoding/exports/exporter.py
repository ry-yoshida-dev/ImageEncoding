from dataclasses import asdict
from pathlib import Path
from typing import ClassVar

import torch
from inference_engine import GraphExporter, GraphExportSettings
from model_downloader import ModelDownloader
from PIL import Image
from transformers import BatchFeature

from ..backends import LoadedModels
from ..features import FeatureExtractor, FeatureKind
from ..model_interfaces.text import TextModel
from ..settings import EncoderSettings
from .graph_role import GraphRole
from .manifest import ImageEncoderManifest
from .text_manifest import TextEncoderManifest


class EncoderExporter:
    """
    Exports the graphs of a checkpoint to ONNX with a dynamic batch size, for ONNX Runtime or a Triton server.

    The image graph is ``FeatureExtractor``, the module PyTorch runs, with the features of the settings baked in; a
    joint image-text checkpoint gets a text graph too. The image processor, the tokenizer and the manifests are saved in
    the export directory, which the settings then name as ``weights`` with ``runtime`` ``ONNX`` or ``TRITON``.
    """

    PROBE_COUNT: ClassVar[int] = 2

    def export(
        self,
        settings: EncoderSettings,
        directory: Path,
        export_settings: GraphExportSettings | None = None,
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
        export_settings : GraphExportSettings | None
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
        graphs: GraphExporter = (GraphExportSettings() if export_settings is None else export_settings).exporter(
            directory, settings.weights
        )
        if models.text_model is None:
            # A directory exported before from a joint image-text checkpoint would otherwise keep its text side.
            (directory / TextEncoderManifest.MANIFEST_FILE).unlink(missing_ok=True)
        else:
            self._export_text(models.text_model, directory, graphs)
        return self._export_images(settings, models, directory, graphs)

    def _export_images(
        self, settings: EncoderSettings, models: LoadedModels, directory: Path, graphs: GraphExporter
    ) -> ImageEncoderManifest:
        extractor: FeatureExtractor = FeatureExtractor(
            models.image_model,
            settings.features,
            settings.features.outputs(settings.backend_parameters.IS_JOINT_SPACE_INCLUDED),
        )
        features: BatchFeature = models.image_processor(
            images=[Image.new("RGB", (64, 64)) for _ in range(self.PROBE_COUNT)], return_tensors="pt"
        )
        # Weights published in half precision are loaded as such, while exported graphs take and return float32.
        graph_name: str = graphs.export(
            GraphRole.IMAGE_ENCODER,
            extractor.float(),
            {name: features[name] for name in extractor.input_names},
            extractor.output_names,
        )
        models.image_processor.save_pretrained(directory)
        manifest: ImageEncoderManifest = ImageEncoderManifest(
            runtime=graphs.runtime,
            backend=settings.backend,
            parameters=asdict(settings.backend_parameters),
            features=settings.features,
            source_weights=settings.weights,
            image_encoder=graph_name,
        )
        manifest.write(directory)
        return manifest

    def _export_text(self, model: TextModel, directory: Path, graphs: GraphExporter) -> None:
        probes: torch.Tensor = torch.ones(self.PROBE_COUNT, model.token_limit, dtype=torch.int64)
        graph_name: str = graphs.export(
            GraphRole.TEXT_ENCODER,
            model.float(),
            {name.value: probes.clone() for name in model.INPUTS},
            (FeatureKind.EMBEDDING.value,),
        )
        model.tokenizer.save_pretrained(directory)
        TextEncoderManifest(
            runtime=graphs.runtime,
            text_encoder=graph_name,
            token_limit=model.token_limit,
            is_lowercased=model.IS_LOWERCASED,
            joint_space=model.joint_space,
        ).write(directory)
