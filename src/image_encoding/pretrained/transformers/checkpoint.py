from dataclasses import dataclass
from enum import StrEnum

from license_kit import License, UseAssessment
from model_downloader import ModelCatalog, ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader


@dataclass(frozen=True)
class TransformersCheckpoint:
    """
    A checkpoint in the folder layout of Hugging Face ``transformers``, whose intended use has been checked.

    Attributes
    ----------
    loader : TransformersLoader
        Loader of its model, image processor and tokenizer.
    use_assessment : UseAssessment | None
        Assessment of the intended use; None when the downloader has no use policy.
    """

    loader: TransformersLoader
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
            Whether weights without a safetensors file are read from their pickle; catalog weights never are.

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
        location: TransformersLocation = model_downloader.locate(
            catalog, weights, licensing=weights_license, revision=revision
        )
        return cls(
            loader=TransformersLoader(
                location.keywords, is_pickle_allowed=is_pickle_allowed and location.weights is None
            ),
            use_assessment=location.assessment,
        )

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
        model_type: str = self.loader.load_model_type()
        for architecture in architectures:
            if architecture.value == model_type:
                return architecture
        supported: str = ", ".join(architecture.value for architecture in architectures)
        raise ValueError(
            f"{self.loader.location} is a {model_type} checkpoint, which belongs to another backend. "
            + f"this one loads: {supported}"
        )
