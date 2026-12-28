from dataclasses import replace
from pathlib import Path

from license_kit import LicenseExpression
from model_downloader import ModelDownloader
from model_loader.transformers import TransformersLoader

from ..image_encoder import ImageEncoder
from ..settings import EncoderSettings
from ..text_encoder import TextEncoder
from .image_encoder import ExportedImageEncoder
from .text_encoder import ExportedTextEncoder


class EncoderExportLoader:
    """
    Creates the encoder of an export directory, its models run by ONNX Runtime or by a Triton server.
    """

    @classmethod
    def load(cls, settings: EncoderSettings, model_downloader: ModelDownloader) -> ImageEncoder:
        """
        Load the encoder of an export directory.

        Parameters
        ----------
        settings : EncoderSettings
            Export directory as ``weights.name``, with the backend, features and ``runtime`` it was made with.
        model_downloader : ModelDownloader
            Its use policy is checked for the weights the export was made from; nothing is downloaded.

        Returns
        -------
        ImageEncoder
            Encoder on the exported models.

        Raises
        ------
        FileNotFoundError
            If ``weights.name`` is not an export directory.
        ValueError
            If the export was made with another backend, features or runtime.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        directory: Path = Path(settings.weights.name)
        exported_models: ExportedImageEncoder = ExportedImageEncoder.read(directory)
        license: LicenseExpression = model_downloader.check_use(
            settings.backend.checkpoint_loader.WEIGHTS, replace(settings.weights, name=exported_models.source_weights)
        )
        cls._check(settings, exported_models, directory)
        # The image processor and the tokenizer were saved as in a checkpoint folder, without its models.
        processors: TransformersLoader = TransformersLoader(
            model_downloader.hub_settings.pretrained_keywords(str(directory))
        )
        return ImageEncoder(
            settings=settings,
            image_processor=processors.load_image_processor(),
            model=settings.execution.open_model(directory, exported_models.image_encoder),
            text_encoder=cls._text_encoder(settings, directory, processors),
            license=license,
        )

    @staticmethod
    def _check(settings: EncoderSettings, exported_models: ExportedImageEncoder, directory: Path) -> None:
        exported_models.check_runtime(settings.execution.runtime, directory)
        for name, exported, requested in (
            ("backend", exported_models.backend, settings.backend),
            ("features", exported_models.features, settings.features),
        ):
            if exported != requested:
                raise ValueError(
                    f"{directory} was exported with {name} {exported}, not {requested}; export the weights again."
                )

    @staticmethod
    def _text_encoder(settings: EncoderSettings, directory: Path, processors: TransformersLoader) -> TextEncoder | None:
        if not settings.backend.checkpoint_loader.IS_JOINT_SPACE_INCLUDED:
            return None
        exported_models: ExportedTextEncoder = ExportedTextEncoder.read(directory)
        return TextEncoder(
            tokenizer=processors.load_tokenizer(),
            model=settings.execution.open_model(directory, exported_models.text_encoder),
            logit_scale=exported_models.logit_scale,
            logit_bias=exported_models.logit_bias,
            token_limit=exported_models.token_limit,
            is_lowercased=exported_models.is_lowercased,
        )
