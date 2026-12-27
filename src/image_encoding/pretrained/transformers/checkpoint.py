from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import transformers.utils.hub
from hugging_face_account import PretrainedKeywords
from license_kit import License, UseAssessment
from model_downloader import DownloadedModel, ModelCatalog, ModelDownloader
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    BaseImageProcessor,
    PreTrainedConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .checkpoint_file import TransformersFile


@dataclass(frozen=True)
class TransformersCheckpoint:
    """
    A checkpoint in the folder layout of Hugging Face ``transformers``, whose intended use has been checked.

    Attributes
    ----------
    keywords : PretrainedKeywords
        Location, revision, token, cache and offline mode of every ``from_pretrained`` call.
    is_pickle_allowed : bool
        Whether weights without a safetensors file are read from their pickle.
    use_assessment : UseAssessment | None
        Assessment of the intended use; None when the downloader has no use policy.
    """

    keywords: PretrainedKeywords
    is_pickle_allowed: bool
    use_assessment: UseAssessment | None

    @classmethod
    def resolve(
        cls,
        catalog: ModelCatalog,
        weights: str,
        weights_license: License | None,
        model_downloader: ModelDownloader,
        *,
        revision: str | None,
        is_pickle_allowed: bool,
    ) -> "TransformersCheckpoint":
        """
        Check the intended use of a checkpoint, then find where it loads from.

        Catalog weights are downloaded at their pinned revision and verified against their digests. Any other
        ``weights``, a local folder or a Hub repository, is assessed before anything is fetched, and fetched by
        ``from_pretrained``.

        Parameters
        ----------
        catalog : ModelCatalog
            Pinned weights of the backend.
        weights : str
            Name or repository id of catalog weights, a local folder, or another Hub repository.
        weights_license : License | None
            License of weights the catalog does not declare; None checks them as undeclared.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.
        revision : str | None
            Branch, tag or commit of a Hub repository the catalog does not declare; None for ``main``.
        is_pickle_allowed : bool
            Whether weights without a safetensors file are read from their pickle.

        Returns
        -------
        TransformersCheckpoint
            The checkpoint to load.

        Raises
        ------
        ValueError
            If ``weights_license`` or ``revision`` is given for catalog weights.
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        """
        if weights in catalog:
            if revision is not None:
                raise ValueError(f"{weights} is catalog weights, which are pinned to a revision.")
            model: DownloadedModel = model_downloader.resolve(catalog, weights, licensing=weights_license)
            return cls(
                keywords=model_downloader.hub_settings.pretrained_keywords(str(model.directory)),
                is_pickle_allowed=False,
                use_assessment=model.assessment,
            )
        use_assessment: UseAssessment | None = model_downloader.assess(catalog, weights, licensing=weights_license)
        return cls(
            keywords=model_downloader.hub_settings.pretrained_keywords(weights, revision=revision),
            is_pickle_allowed=is_pickle_allowed,
            use_assessment=use_assessment,
        )

    def load[ModelT: PreTrainedModel](self, model_class: type[ModelT], **options: bool) -> ModelT:
        """
        Load the model of the checkpoint on the CPU.

        Parameters
        ----------
        model_class : type[ModelT]
            Class of ``transformers`` for the architecture ``model_type`` names.
        **options : bool
            Arguments of the constructor of the class.

        Returns
        -------
        ModelT
            Loaded model.

        Raises
        ------
        OSError
            If the checkpoint has no weights, or only pickled ones and ``is_pickle_allowed`` is False.
        """
        from_pretrained: Callable[..., ModelT] = cast(Callable[..., ModelT], model_class.from_pretrained)
        # None prefers safetensors and else reads the pickle, which transformers opens with weights_only=True.
        return from_pretrained(use_safetensors=None if self.is_pickle_allowed else True, **options, **self.keywords)

    @property
    def model_type(self) -> str:
        """
        Architecture named by ``config.json``, read without loading weights.

        Returns
        -------
        str
            ``model_type`` of the configuration, open to every architecture of ``transformers``.

        Raises
        ------
        OSError
            If the checkpoint has no configuration.
        ValueError
            If the configuration names no architecture.
        """
        values: dict[str, object] = PreTrainedConfig.get_config_dict(**self.keywords)[0]
        model_type: object = values.get("model_type")
        if not isinstance(model_type, str):
            raise ValueError(
                f"the configuration of {self.keywords['pretrained_model_name_or_path']} has no model_type."
            )
        return model_type

    def architecture[ArchitectureT: StrEnum](self, architectures: type[ArchitectureT]) -> ArchitectureT:
        """
        Find which architecture of a backend the checkpoint has.

        Parameters
        ----------
        architectures : type[ArchitectureT]
            Architectures the backend loads, whose values are ``model_type`` names.

        Returns
        -------
        ArchitectureT
            The member naming ``model_type``.

        Raises
        ------
        OSError
            If the checkpoint has no configuration.
        ValueError
            If the backend does not load the architecture of the checkpoint.
        """
        model_type: str = self.model_type
        for architecture in architectures:
            if architecture.value == model_type:
                return architecture
        supported: str = ", ".join(architecture.value for architecture in architectures)
        raise ValueError(
            f"{self.keywords['pretrained_model_name_or_path']} is a {model_type} checkpoint, which belongs to another "
            + f"backend. this one loads: {supported}"
        )

    @property
    def is_image_processor_included(self) -> bool:
        """
        Whether the checkpoint says how its images are prepared.

        Returns
        -------
        bool
            False when ``preprocessor_config.json`` is missing, as in some CLIP conversions.
        """
        keywords: PretrainedKeywords = self.keywords
        path: str | None = transformers.utils.hub.cached_file(
            keywords["pretrained_model_name_or_path"],
            TransformersFile.IMAGE_PROCESSOR.value,
            revision=keywords["revision"],
            token=keywords["token"],
            cache_dir=keywords["cache_dir"],
            local_files_only=keywords["local_files_only"],
            _raise_exceptions_for_missing_entries=False,
        )
        return path is not None

    def image_processor(self) -> BaseImageProcessor:
        """
        Load the image processor of ``preprocessor_config.json``.

        Returns
        -------
        BaseImageProcessor
            Processor running on torchvision, on whatever device its images are on.
        """
        processor: BaseImageProcessor = cast(BaseImageProcessor, AutoImageProcessor.from_pretrained(**self.keywords))
        return processor

    def tokenizer(self) -> PreTrainedTokenizerBase:
        """
        Load the tokenizer of a joint image-text checkpoint.

        Returns
        -------
        PreTrainedTokenizerBase
            Tokenizer of the checkpoint.
        """
        tokenizer: PreTrainedTokenizerBase = cast(
            PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(**self.keywords)
        )
        return tokenizer
