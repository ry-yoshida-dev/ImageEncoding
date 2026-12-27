from abc import ABC, abstractmethod
from typing import ClassVar

import torch
from model_downloader import ModelCatalog, ModelDownloader
from transformers import BaseImageProcessor

from ..results import CnnFeatures, LayerFeatures, TensorLayout
from ..settings import FeatureSettings, WeightsSettings
from .models import ImageModel, TextModel


class CheckpointLoader(ABC):
    """
    Loads the checkpoints of one backend, and says what its models return.

    Attributes
    ----------
    WEIGHTS : ModelCatalog
        Checkpoints of the backend that are pinned, verified and licensed; others are loaded from the Hub or a folder.
    LAYER_TYPE : type[LayerFeatures[torch.Tensor]]
        Features a layer of the image model holds: a feature map, or patch tokens with or without a class token.
    IS_EMBEDDING_INCLUDED : bool
        Whether the image model has a head, whose output, the embedding, is then the global feature of an image instead
        of the average or class token it is made from.
    IS_JOINT_SPACE_INCLUDED : bool
        Whether the embedding lies in a joint space with texts, which a text model embeds.
    """

    WEIGHTS: ClassVar[ModelCatalog]
    LAYER_TYPE: ClassVar[type[LayerFeatures[torch.Tensor]]]
    IS_EMBEDDING_INCLUDED: ClassVar[bool]
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool]

    @classmethod
    def layout(cls, features: FeatureSettings) -> TensorLayout:
        """
        Say which arrays the image model returns.

        Parameters
        ----------
        features : FeatureSettings
            Features the settings ask for.

        Returns
        -------
        TensorLayout
            Tensors of the image model and the result they are arranged in.
        """
        return TensorLayout(
            settings=features, layer_type=cls.LAYER_TYPE, is_embedding_included=cls.IS_EMBEDDING_INCLUDED
        )

    @classmethod
    def check(cls, weights: WeightsSettings, features: FeatureSettings) -> None:
        """
        Refuse settings the backend would have to ignore.

        Parameters
        ----------
        weights : WeightsSettings
            Weights the settings name.
        features : FeatureSettings
            Features the settings ask for.

        Raises
        ------
        ValueError
            If pinned weights are given a license, or an option does not apply to the backend.
        """
        if weights.license is not None and weights.name in cls.WEIGHTS:
            raise ValueError(f"{weights.name} declares its own licensing; weights.license is for other weights.")
        if cls.LAYER_TYPE is CnnFeatures and not features.is_layer_normalized:
            raise ValueError("a CNN has no final layer norm to leave out; leave is_layer_normalized at true.")
        if features.is_patch_mean_embedded and not cls.IS_JOINT_SPACE_INCLUDED:
            raise ValueError("is_patch_mean_embedded is for CLIP and SigLIP.")

    @classmethod
    @abstractmethod
    def load(
        cls, weights: WeightsSettings, features: FeatureSettings, model_downloader: ModelDownloader
    ) -> tuple[ImageModel, BaseImageProcessor, TextModel | None]:
        """
        Load the models of a checkpoint, checking the intended use before anything is downloaded.

        Parameters
        ----------
        weights : WeightsSettings
            Weights to load.
        features : FeatureSettings
            Features the image model returns.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        tuple[ImageModel, BaseImageProcessor, TextModel | None]
            Image model, the image processor preparing its inputs, and the text model of a joint image-text checkpoint;
            on the CPU.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        IndexError
            If a requested layer is not one of the model.
        ValueError
            If the checkpoint has another architecture, or local features are requested of a model whose images have
            grids of different shapes.
        """
