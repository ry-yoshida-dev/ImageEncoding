from abc import abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import override

from license_kit import License, UseAssessment
from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader

from ..features import FeatureExtraction, FeatureLayout
from .loaded_models import LoadedModels
from .parameters import EncoderParameters


@dataclass(frozen=True, kw_only=True)
class TransformersParameters(EncoderParameters):
    """
    Parameters shared by the backends whose checkpoints Hugging Face ``transformers`` loads.

    ``weights`` of the settings is then a name or repository id of catalog weights, a local folder, or any other Hub
    repository.

    Attributes
    ----------
    revision : str | None
        Branch, tag or commit of a Hub repository the catalog does not declare; None for ``main``. Catalog weights are
        pinned, so it must be None for them.
    is_pickle_allowed : bool
        Whether a checkpoint published without safetensors weights is read from its pickle, unpickling tensors only
        (``weights_only=True``); False refuses it. Catalog weights are always safetensors.
    """

    revision: str | None = None
    is_pickle_allowed: bool = False

    @override
    def load(
        self,
        weights: str,
        weights_license: License | None,
        model_downloader: ModelDownloader,
        features: FeatureExtraction,
    ) -> LoadedModels:
        location: TransformersLocation = model_downloader.locate(
            self.WEIGHTS, weights, licensing=weights_license, revision=self.revision
        )
        return self._load(
            TransformersLoader(
                location.keywords, is_pickle_allowed=self.is_pickle_allowed and location.weights is None
            ),
            location.assessment,
            self.layout(features),
        )

    @abstractmethod
    def _load(
        self, loader: TransformersLoader, use_assessment: UseAssessment | None, layout: FeatureLayout
    ) -> LoadedModels:
        """
        Load the models of a checkpoint whose use has been checked, after checking its architecture.
        """

    @staticmethod
    def _architecture[ArchitectureT: StrEnum](
        loader: TransformersLoader, architectures: type[ArchitectureT]
    ) -> ArchitectureT:
        """
        Member of ``architectures`` whose value is the ``model_type`` of the checkpoint; a ValueError if there is none.
        """
        model_type: str = loader.load_model_type()
        for architecture in architectures:
            if architecture.value == model_type:
                return architecture
        supported: str = ", ".join(architecture.value for architecture in architectures)
        raise ValueError(
            f"{loader.location} is a {model_type} checkpoint, which belongs to another backend. "
            + f"this one loads: {supported}"
        )
