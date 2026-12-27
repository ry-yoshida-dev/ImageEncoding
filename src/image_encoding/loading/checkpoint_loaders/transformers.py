from abc import abstractmethod
from typing import override

from model_downloader import ModelDownloader, TransformersLocation
from model_loader.transformers import TransformersLoader
from transformers import BaseImageProcessor, PreTrainedModel

from ...results import TensorLayout
from ...settings import FeatureSettings, WeightsSettings
from ..checkpoint_loader import CheckpointLoader
from ..models import ImageModel, TextModel


class TransformersCheckpointLoader(CheckpointLoader):
    """
    Loads the checkpoints Hugging Face ``transformers`` reads: a pinned one, a local folder, or any Hub repository.
    """

    @classmethod
    @override
    def load(
        cls, weights: WeightsSettings, features: FeatureSettings, model_downloader: ModelDownloader
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        location: TransformersLocation = model_downloader.locate(
            cls.WEIGHTS, weights.name, licensing=weights.license, revision=weights.revision
        )
        return cls._load(
            TransformersLoader(
                location.keywords, is_pickle_allowed=weights.is_pickle_allowed and location.weights is None
            ),
            cls.layout(features),
        )

    @classmethod
    @abstractmethod
    def _load(
        cls, loader: TransformersLoader, layout: TensorLayout
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        """
        Load the models of a checkpoint whose use has been checked, after checking its architecture.
        """

    @staticmethod
    def _load_model[ModelT: PreTrainedModel](
        loader: TransformersLoader, model_classes: tuple[type[ModelT], ...], **options: bool
    ) -> ModelT:
        """
        Load the checkpoint as the one of ``model_classes`` its ``model_type`` names; a ValueError if there is none.
        """
        model_type: str = loader.load_model_type()
        supported: dict[str, type[ModelT]] = {
            model.config_class.model_type: model for model in model_classes if model.config_class is not None
        }
        if model_type not in supported:
            raise ValueError(
                f"{loader.location} is a {model_type} checkpoint, which belongs to another backend. "
                + f"this one loads: {', '.join(supported)}"
            )
        return loader.load_model(supported[model_type], **options)
