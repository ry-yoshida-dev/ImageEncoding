from pathlib import Path

from license_kit import UseAssessment
from model_downloader import ModelDownloader

from ..backends import EncoderParameters
from ..encoder import ImageEncoder
from ..pretrained.transformers import TransformersCheckpoint
from ..settings import EncoderSettings
from ..text_encoder import TextEncoder
from .manifest import ImageEncoderManifest
from .text_manifest import TextEncoderManifest


class EncoderExportLoader:
    """
    Creates the encoder of an export directory, its graphs run by ONNX Runtime or by a Triton server.
    """

    @classmethod
    def load(cls, settings: EncoderSettings, model_downloader: ModelDownloader) -> ImageEncoder:
        """
        Load the encoder of an export directory.

        Parameters
        ----------
        settings : EncoderSettings
            Export directory as ``weights``, with the backend, parameters, features and ``runtime`` it was made with.
        model_downloader : ModelDownloader
            Its use policy is checked for the weights the export was made from; nothing is downloaded.

        Returns
        -------
        ImageEncoder
            Encoder on the exported graphs.

        Raises
        ------
        FileNotFoundError
            If ``weights`` is not an export directory.
        ValueError
            If the export was made with another backend, parameters, features or runtime.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        directory: Path = Path(settings.weights)
        manifest: ImageEncoderManifest = ImageEncoderManifest.read(directory)
        use_assessment: UseAssessment | None = model_downloader.assess(
            settings.backend_parameters.WEIGHTS, manifest.source_weights, licensing=settings.weights_license
        )
        cls._check(settings, manifest, directory)
        # The image processor and the tokenizer were saved as in a checkpoint folder, without its models.
        processors: TransformersCheckpoint = TransformersCheckpoint(
            model_downloader.hub_settings.pretrained_keywords(str(directory)),
            is_pickle_allowed=False,
            use_assessment=use_assessment,
        )
        return ImageEncoder(
            settings,
            processors.image_processor(),
            settings.open_graph(directory, manifest.image_encoder),
            cls._text_encoder(settings, directory, processors),
            use_assessment,
        )

    @staticmethod
    def _check(settings: EncoderSettings, manifest: ImageEncoderManifest, directory: Path) -> None:
        parameters: EncoderParameters = EncoderSettings(
            backend=manifest.backend, parameters=manifest.parameters, weights=manifest.source_weights
        ).backend_parameters
        for name, exported, requested in (
            ("runtime", manifest.runtime, settings.runtime),
            ("backend", manifest.backend, settings.backend),
            ("parameters", parameters, settings.backend_parameters),
            ("features", manifest.features, settings.features),
        ):
            if exported != requested:
                raise ValueError(
                    f"{directory} was exported with {name} {exported}, not {requested}; export the weights again."
                )

    @staticmethod
    def _text_encoder(
        settings: EncoderSettings, directory: Path, processors: TransformersCheckpoint
    ) -> TextEncoder | None:
        if not settings.backend_parameters.IS_JOINT_SPACE_INCLUDED:
            return None
        manifest: TextEncoderManifest = TextEncoderManifest.read(directory)
        return TextEncoder(
            processors.tokenizer(),
            settings.open_graph(directory, manifest.text_encoder),
            manifest.joint_space,
            token_limit=manifest.token_limit,
            is_lowercased=manifest.is_lowercased,
        )
