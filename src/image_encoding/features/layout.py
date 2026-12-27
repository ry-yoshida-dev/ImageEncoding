from collections.abc import Mapping
from dataclasses import dataclass

import torch
from array_type import Float32Array

from .extraction import FeatureExtraction
from .family import ModelFamily
from .global_pooling import GlobalPooling
from .joint_result import JointImageFeatures
from .kind import FeatureKind
from .layers import (
    ClassTokenFeatures,
    CnnFeatures,
    GlobalOnlyFeatures,
    LayerFeatures,
    PooledCnnFeatures,
    PooledTokenFeatures,
)
from .output import FeatureOutput
from .result import ImageFeatures


@dataclass(frozen=True, kw_only=True)
class FeatureLayout:
    """
    Which arrays an image model returns for the features the settings ask for, and the result they are arranged in.

    The image model computes ``outputs`` and the encoder reads them back with ``arrange``, on any runtime.

    Attributes
    ----------
    extraction : FeatureExtraction
        Features the settings ask for.
    family : ModelFamily
        Family of the image model.
    head_pooling : GlobalPooling
        Pooling of the last layer the model's own head equals; ``HEAD`` for a head that is none of the others.
    is_joint_space_included : bool
        Whether images are also embedded into a joint space with texts.
    """

    extraction: FeatureExtraction
    family: ModelFamily
    head_pooling: GlobalPooling
    is_joint_space_included: bool

    @property
    def last_pooling(self) -> GlobalPooling:
        """
        How the last layer is pooled.

        Returns
        -------
        GlobalPooling
            Pooling of the settings, with ``HEAD`` replaced by the pooling it equals.
        """
        pooling: GlobalPooling = self.extraction.global_pooling
        return self.head_pooling if pooling is GlobalPooling.HEAD else pooling

    @property
    def last_type(self) -> type[LayerFeatures[torch.Tensor]]:
        """
        Type of the features of the last layer.

        Returns
        -------
        type[LayerFeatures[torch.Tensor]]
            Type holding its arrays.
        """
        return self._layer_type(self.last_pooling)

    @property
    def layer_types(self) -> dict[int, type[LayerFeatures[torch.Tensor]]]:
        """
        Types of the features of the requested intermediate layers.

        Returns
        -------
        dict[int, type[LayerFeatures[torch.Tensor]]]
            Type holding the arrays of each layer, by its number in the settings.
        """
        layer_type: type[LayerFeatures[torch.Tensor]] = self._layer_type(self.extraction.layer_global_pooling)
        return dict.fromkeys(self.extraction.layers, layer_type)

    @property
    def outputs(self) -> tuple[FeatureOutput, ...]:
        """
        Outputs of the image model, in output order.

        Returns
        -------
        tuple[FeatureOutput, ...]
            Arrays of the last layer, those of each requested layer, then the embedding of a joint image-text model.
        """
        embedding: tuple[FeatureOutput, ...] = (
            (FeatureOutput(FeatureKind.EMBEDDING),) if self.is_joint_space_included else ()
        )
        return (
            *(FeatureOutput(kind) for kind in self.last_type.KINDS),
            *(FeatureOutput(kind, layer) for layer, held in self.layer_types.items() for kind in held.KINDS),
            *embedding,
        )

    def arrange[ValueT: (Float32Array, torch.Tensor)](
        self, values: Mapping[FeatureOutput, ValueT]
    ) -> ImageFeatures[ValueT]:
        """
        Arrange the outputs of the image model by their meaning.

        Parameters
        ----------
        values : Mapping[FeatureOutput, ValueT]
            Array of each of ``outputs``.

        Returns
        -------
        ImageFeatures[ValueT]
            Features of the images; ``JointImageFeatures`` for a joint image-text model.
        """
        if self.is_joint_space_included:
            return JointImageFeatures.from_outputs(values, self.last_type, self.layer_types)
        return ImageFeatures.from_outputs(values, self.last_type, self.layer_types)

    def _layer_type(self, pooling: GlobalPooling) -> type[LayerFeatures[torch.Tensor]]:
        if not self.extraction.is_local_included:
            return GlobalOnlyFeatures
        is_scaled: bool = self.extraction.is_l2_normalized
        match self.family:
            case ModelFamily.CNN:
                return CnnFeatures if pooling is GlobalPooling.MEAN and not is_scaled else PooledCnnFeatures
            case ModelFamily.VISION_TRANSFORMER:
                is_class_token: bool = pooling is GlobalPooling.CLASS_TOKEN and not is_scaled
                return ClassTokenFeatures if is_class_token else PooledTokenFeatures
