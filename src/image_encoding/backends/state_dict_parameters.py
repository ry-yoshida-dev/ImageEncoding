from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import override

import torch
from license_kit import License, UseAssessment
from model_downloader import DownloadedModel, ModelDownloader
from model_loader import StateDictLoader

from ..features import FeatureExtraction, FeatureLayout
from .loaded_models import LoadedModels
from .parameters import EncoderParameters


@dataclass(frozen=True, kw_only=True)
class StateDictParameters(EncoderParameters):
    """
    Parameters shared by the backends whose checkpoints are ``.pth`` files of parameters by name.

    ``weights`` of the settings is then a name of catalog weights or a local file. Only catalog weights, which are
    pinned to a digest, may be in the format of PyTorch before 1.6.
    """

    @override
    def load(
        self,
        weights: str,
        weights_license: License | None,
        model_downloader: ModelDownloader,
        features: FeatureExtraction,
    ) -> LoadedModels:
        model: DownloadedModel = model_downloader.resolve(self.WEIGHTS, weights, licensing=weights_license)
        loader: StateDictLoader = StateDictLoader(is_legacy_format_allowed=model.weights is not None)
        return self._load(loader.load(model.path), model.assessment, self.layout(features))

    @abstractmethod
    def _load(
        self, state: Mapping[str, torch.Tensor], use_assessment: UseAssessment | None, layout: FeatureLayout
    ) -> LoadedModels:
        """
        Build the models from the parameters of a checkpoint whose use has been checked.
        """
