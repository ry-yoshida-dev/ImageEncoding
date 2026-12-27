from abc import abstractmethod
from dataclasses import dataclass
from typing import override

from license_kit import License
from model_downloader import ModelDownloader

from ..pretrained.transformers import TransformersCheckpoint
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
    def load(self, weights: str, weights_license: License | None, model_downloader: ModelDownloader) -> LoadedModels:
        return self._load(
            TransformersCheckpoint.resolve(
                self.WEIGHTS,
                weights,
                weights_license,
                model_downloader,
                revision=self.revision,
                is_pickle_allowed=self.is_pickle_allowed,
            )
        )

    @abstractmethod
    def _load(self, checkpoint: TransformersCheckpoint) -> LoadedModels:
        """
        Load the models of a checkpoint whose use has been checked, after checking its architecture.
        """
