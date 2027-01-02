from abc import abstractmethod
from collections.abc import Mapping
from typing import override

import torch
from model_downloader import DownloadedModel, ModelDownloader, WeightsSettings
from model_loader import StateDictLoader
from transformers import BaseImageProcessor

from ...results import TensorLayout
from ...settings import FeatureSettings
from ..checkpoint_loader import CheckpointLoader
from ..models import ImageModel, TextModel


class StateDictCheckpointLoader(CheckpointLoader):
    """
    Loads ``.pth`` files of parameters by name: a pinned one or a local file. Only pinned ones, whose digest is checked,
    may be in the format of PyTorch before 1.6.
    """

    @classmethod
    @override
    def load(
        cls, weights: WeightsSettings, features: FeatureSettings, model_downloader: ModelDownloader
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        model: DownloadedModel = model_downloader.resolve(cls.WEIGHTS, weights)
        loader: StateDictLoader = StateDictLoader(is_legacy_format_allowed=weights.name in cls.WEIGHTS)
        return cls._load(loader.load(model.weights_path), cls.layout(features))

    @classmethod
    @abstractmethod
    def _load(
        cls, state: Mapping[str, torch.Tensor], layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        """
        Build the models from the parameters of a checkpoint whose use has been checked.
        """
