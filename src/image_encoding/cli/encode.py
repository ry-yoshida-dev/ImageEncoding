import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, TextIO

import numpy as np
from array_type import Float32Array
from hugging_face_account import HubSettings
from image_container import HighBitDepth, ImageExtension, ImageFormat, ImageIterator
from inference_engine import Device, Precision, RuntimeSettings
from model_downloader import ModelDownloader

from ..encoder_loader import EncoderLoader
from ..image_encoder import ImageEncoder
from ..loading import CheckpointLoader
from ..presets import ENCODER_PRESETS
from ..results import ImageFeatures
from ..settings import EncoderSettings


class EncodeCommand:
    """
    Command line encoding image files and directories, and texts, into feature files.

    Settings come from a packaged preset (``--preset clip/openai_vit_b16``) or a YAML file in the preset format
    (``--config``); the other options override them. Each image gets ``<stem>.npz`` in the output directory, holding its
    features by name (``global_feature``, ``local_feature_map``, ``layer_<i>_global_feature``,
    ``layer_<i>_local_feature_map``), without the batch axis; local features are channel first on the image grid for
    every model. ``--texts`` writes ``TEXT_FILE`` with the text embeddings of
    CLIP and SigLIP and the texts themselves. Weights are fetched with the token of ``HF_TOKEN`` or the stored login;
    ``--hub-cache-directory`` and ``--offline`` choose the cache and forbid requests. Images are read one mini-batch at
    a time, upright as their EXIF orientation says; files that cannot be used are reported on the error stream and
    skipped. Invalid arguments are reported before the model is loaded.

    Installed as the ``image-encode`` script.
    """

    TEXT_FILE: ClassVar[str] = "texts.npz"
    TEXT_ARRAY: ClassVar[str] = "text"
    GLOBAL_ARRAY: ClassVar[str] = "global_feature"
    LOCAL_ARRAY: ClassVar[str] = "local_feature_map"
    EMBEDDING_ARRAY: ClassVar[str] = "embedding"
    IMAGE_EXTENSIONS: ClassVar[tuple[ImageExtension, ...]] = (
        ImageExtension.JPG,
        ImageExtension.JPEG,
        ImageExtension.PNG,
        ImageExtension.BMP,
        ImageExtension.WEBP,
        ImageExtension.GIF,
        ImageExtension.TIFF,
    )

    @classmethod
    def main(cls, arguments: Sequence[str] | None = None) -> None:
        """
        Run the command, printing progress to standard output and warnings to standard error.

        Parameters
        ----------
        arguments : Sequence[str] | None
            Command-line arguments without the program name; ``None`` reads ``sys.argv``.
        """
        cls.run(sys.argv[1:] if arguments is None else arguments, sys.stdout, sys.stderr)

    @classmethod
    def run(cls, arguments: Sequence[str], output: TextIO, warnings: TextIO) -> None:
        """
        Parse the arguments, encode every image and text and write their files.

        Parameters
        ----------
        arguments : Sequence[str]
            Command-line arguments without the program name.
        output : TextIO
            Stream one line per written file goes to.
        warnings : TextIO
            Stream skipped image files are reported on.

        Raises
        ------
        SystemExit
            If the arguments are invalid, e.g. a missing path, an unknown preset or invalid settings.
        """
        parser: argparse.ArgumentParser = cls._parser()
        namespace: argparse.Namespace = parser.parse_args(arguments)
        if namespace.list_presets:
            output.write("\n".join(ENCODER_PRESETS.names()) + "\n")
            return
        if (not namespace.images and not namespace.texts) or namespace.output_directory is None:
            parser.error("images or --texts, and --output-directory, are required.")
        try:
            image_paths: list[str] = (
                ImageIterator.find_paths(
                    namespace.images, is_recursive=namespace.recursive, extensions=cls.IMAGE_EXTENSIONS
                )
                if namespace.images
                else []
            )
            cls._validate_output_names(image_paths)
            settings: EncoderSettings = cls._settings(namespace)
            checkpoint_loader: type[CheckpointLoader] = settings.backend.checkpoint_loader
            checkpoint_loader.check(settings.features)
            if namespace.texts and not checkpoint_loader.IS_JOINT_SPACE_INCLUDED:
                raise ValueError(f"--texts needs a backend with a text model; {settings.backend} has none.")
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error.args[0]) if error.args else repr(error))
        output_directory: Path = namespace.output_directory
        output_directory.mkdir(parents=True, exist_ok=True)
        hub_cache_directory: Path | None = namespace.hub_cache_directory
        encoder: ImageEncoder = EncoderLoader.load(
            settings,
            ModelDownloader(
                hub_settings=HubSettings(
                    cache_directory=None if hub_cache_directory is None else str(hub_cache_directory),
                    is_offline=bool(namespace.offline),
                )
            ),
        )
        if image_paths:
            cls._encode_images(
                encoder, image_paths, output_directory, output, warnings, is_l2_normalized=bool(namespace.l2_normalized)
            )
        if encoder.text_encoder is not None and namespace.texts:
            embeddings: Float32Array = encoder.text_encoder.encode(
                namespace.texts, is_l2_normalized=bool(namespace.l2_normalized)
            )
            cls._write_texts(namespace.texts, embeddings, output_directory / cls.TEXT_FILE, output)

    @classmethod
    def _encode_images(
        cls,
        encoder: ImageEncoder,
        image_paths: list[str],
        output_directory: Path,
        output: TextIO,
        warnings: TextIO,
        *,
        is_l2_normalized: bool,
    ) -> None:
        images: ImageIterator = ImageIterator(
            ImageFormat.PIL,
            image_paths,
            high_bit_depth=HighBitDepth.RAISE,
            is_unreadable_skipped=True,
            warnings=warnings,
        )
        for features in encoder.iter_encode_images(images):
            arrays: dict[str, Float32Array] = cls._arrays(encoder.settings, features, is_l2_normalized=is_l2_normalized)
            for row in range(features.image_count):
                path: str = images.pending_paths.popleft()
                destination: Path = output_directory / f"{Path(path).stem}.npz"
                np.savez(
                    destination,
                    allow_pickle=False,
                    **{name: values[row] for name, values in arrays.items()},
                )
                output.write(f"{path}: {destination}\n")
                output.flush()
        if images.skipped:
            warnings.write(f"skipped {len(images.skipped)} of {len(image_paths)} image files.\n")

    @classmethod
    def _arrays(
        cls, settings: EncoderSettings, features: ImageFeatures[Float32Array], *, is_l2_normalized: bool
    ) -> dict[str, Float32Array]:
        """
        Features by the names they have in the files, the same for every family of models.
        """
        arrays: dict[str, Float32Array] = {
            cls.GLOBAL_ARRAY: features.l2_normalized_global_feature if is_l2_normalized else features.global_feature
        }
        for number, layer in features.layers.items():
            arrays[f"layer_{number}_{cls.GLOBAL_ARRAY}"] = (
                layer.l2_normalized_global_feature if is_l2_normalized else layer.global_feature
            )
        if settings.features.is_local_included:
            arrays[cls.LOCAL_ARRAY] = features.local_feature_map
            for number, layer in features.layers.items():
                arrays[f"layer_{number}_{cls.LOCAL_ARRAY}"] = layer.local_feature_map
        return arrays

    @classmethod
    def _write_texts(cls, texts: list[str], embeddings: Float32Array, destination: Path, output: TextIO) -> None:
        np.savez(
            destination,
            allow_pickle=False,
            **{
                cls.EMBEDDING_ARRAY: embeddings,
                cls.TEXT_ARRAY: np.asarray(texts, dtype=np.str_),
            },
        )
        output.write(f"{len(texts)} texts: {destination}\n")

    @staticmethod
    def _parser() -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="image-encode", description="Encode images, and texts, into features with any supported encoder."
        )
        parser.add_argument("images", nargs="*", help="image files or directories")
        parser.add_argument("--texts", nargs="+", help="texts to embed with CLIP or SigLIP, e.g. 'a photo of a dog'")
        parser.add_argument("--output-directory", type=Path, help="directory receiving <stem>.npz and texts.npz")
        parser.add_argument("--recursive", action="store_true", help="search sub-directories too")
        source = parser.add_mutually_exclusive_group()
        source.add_argument("--preset", help="packaged preset as backend/name, e.g. clip/openai_vit_b16")
        source.add_argument("--config", type=Path, help="YAML file in the preset format")
        parser.add_argument("--layers", type=int, nargs="+", help="layers to return besides the last, e.g. 4 8 -2")
        parser.add_argument(
            "--l2-normalized", action="store_true", help="scale global features and embeddings to unit length"
        )
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--device", type=Device, choices=list(Device))
        parser.add_argument("--precision", type=Precision, choices=list(Precision))
        parser.add_argument("--hub-cache-directory", type=Path, help="Hugging Face cache; omitted uses HF_HUB_CACHE")
        parser.add_argument("--offline", action="store_true", help="load weights from the Hugging Face cache only")
        parser.add_argument("--list-presets", action="store_true", help="print the packaged presets and exit")
        return parser

    @staticmethod
    def _settings(namespace: argparse.Namespace) -> EncoderSettings:
        if namespace.preset is None and namespace.config is None:
            raise ValueError("--preset or --config is required.")
        settings: EncoderSettings = (
            ENCODER_PRESETS.load_file(namespace.config)
            if namespace.preset is None
            else ENCODER_PRESETS.load(namespace.preset)
        )
        execution: RuntimeSettings = settings.execution
        return replace(
            settings,
            features=settings.features
            if namespace.layers is None
            else replace(settings.features, layers=tuple(namespace.layers)),
            execution=replace(
                execution,
                batch_size=execution.batch_size if namespace.batch_size is None else namespace.batch_size,
                device=execution.device if namespace.device is None else namespace.device,
                precision=execution.precision if namespace.precision is None else namespace.precision,
            ),
        )

    @classmethod
    def _validate_output_names(cls, image_paths: list[str]) -> None:
        stem_counts: Counter[str] = Counter(Path(path).stem for path in image_paths)
        repeated_stems: list[str] = sorted(stem for stem, count in stem_counts.items() if count > 1)
        if repeated_stems:
            raise ValueError(f"images would overwrite each other's output, sharing the names {repeated_stems}.")
        texts_stem: str = Path(cls.TEXT_FILE).stem
        if texts_stem in stem_counts:
            raise ValueError(f"an image named {texts_stem!r} would collide with {cls.TEXT_FILE}.")
