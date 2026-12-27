from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

from license_kit import License
from model_downloader import ModelCatalog, ModelDownloader

from ..features import FeatureSettings, ModelFamily, TensorLayout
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
    IS_HEAD_INCLUDED : bool
        Whether the image model pools the last layer with a head of its own, whose vector is neither the average of a
        feature map nor the class token.
    IS_CLASS_TOKEN_INCLUDED : bool
        Whether the layers have a class token, which is then their global feature.
    IS_JOINT_SPACE_INCLUDED : bool
        Whether images are also embedded into a joint space with texts, which a text model embeds.
    """

    WEIGHTS: ClassVar[ModelCatalog]
    FAMILY: ClassVar[ModelFamily]
    IS_HEAD_INCLUDED: ClassVar[bool]
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool]
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool]

    def layout(self, features: FeatureSettings) -> TensorLayout:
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
            settings=features,
            family=self.FAMILY,
            is_class_token_included=self.IS_CLASS_TOKEN_INCLUDED,
            is_head_included=self.IS_HEAD_INCLUDED,
            is_joint_space_included=self.IS_JOINT_SPACE_INCLUDED,
        )

    @abstractmethod
    def load(
        self,
        weights: str,
        weights_license: License | None,
        model_downloader: ModelDownloader,
        features: FeatureSettings,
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
        features : FeatureSettings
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
