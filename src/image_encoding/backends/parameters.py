from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from license_kit import License
from model_downloader import ModelCatalog, ModelDownloader

from ..features import FeatureExtraction, FeatureLayout, GlobalPooling, ModelFamily
from .loaded_models import LoadedModels


@dataclass(frozen=True, kw_only=True)
class EncoderParameters(ABC):
    """
    What only one backend needs, the ``parameters`` section of ``EncoderSettings``, which also loads the models
    of the backend.

    Each backend's dataclass holds only its own fields. An export is only loaded with the parameters it was made with.

    Attributes
    ----------
    WEIGHTS : ModelCatalog
        Checkpoints of the backend that are pinned, verified and licensed; others are loaded from the Hub or a folder.
    FAMILY : ModelFamily
        Family of the image model, which decides what its layers hold.
    HEAD_POOLING : GlobalPooling
        Pooling of the last layer the head of the image model equals: ``MEAN`` or ``CLASS_TOKEN``, or ``HEAD`` when it
        is none of the others.
    IS_CLASS_TOKEN_INCLUDED : bool
        Whether the layers have a class token, which ``GlobalPooling.CLASS_TOKEN`` takes.
    IS_JOINT_SPACE_INCLUDED : bool
        Whether images are also embedded into a joint space with texts, which a text model embeds.
    """

    WEIGHTS: ClassVar[ModelCatalog]
    FAMILY: ClassVar[ModelFamily]
    HEAD_POOLING: ClassVar[GlobalPooling]
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool]
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool]

    def layout(self, features: FeatureExtraction) -> FeatureLayout:
        """
        Say which arrays the image model returns.

        Parameters
        ----------
        features : FeatureExtraction
            Features the settings ask for.

        Returns
        -------
        FeatureLayout
            Outputs of the image model and the result they are arranged in.
        """
        return FeatureLayout(
            extraction=features,
            family=self.FAMILY,
            head_pooling=self.HEAD_POOLING,
            is_joint_space_included=self.IS_JOINT_SPACE_INCLUDED,
        )

    @abstractmethod
    def load(
        self,
        weights: str,
        weights_license: License | None,
        model_downloader: ModelDownloader,
        features: FeatureExtraction,
    ) -> LoadedModels:
        """
        Load the models of a checkpoint, checking the intended use before anything is downloaded.

        Parameters
        ----------
        weights : str
            Name of ``WEIGHTS``, or where other weights are.
        weights_license : License | None
            License of weights the catalog does not declare; None checks them as undeclared.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.
        features : FeatureExtraction
            Features the image model returns.

        Returns
        -------
        LoadedModels
            Models on the CPU, with what prepares their inputs.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        IndexError
            If a requested layer is not one of the model.
        ValueError
            If the checkpoint has another architecture, or ``weights_license`` is given for catalog weights,
            or local features are requested of a model whose images have grids of different shapes.
        """
