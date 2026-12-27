from collections.abc import Mapping
from dataclasses import dataclass

import torch
from array_type import Float32Array

from .image import ImageFeatures
from .joint_image import JointImageFeatures
from .layers import (
    ClassTokenFeatures,
    CnnFeatures,
    GlobalOnlyFeatures,
    LayerFeatures,
    PooledCnnFeatures,
    PooledTokenFeatures,
)
from .model_family import ModelFamily
from .model_tensor import ModelTensor
from .settings import FeatureSettings
from .tensor_kind import TensorKind


@dataclass(frozen=True, kw_only=True)
class TensorLayout:
    """
    Which arrays an image model returns for the features the settings ask for, and the result they are arranged in.

    The image model computes ``tensors`` and the encoder reads them back with ``arrange``, on any runtime.

    Attributes
    ----------
    settings : FeatureSettings
        Features the settings ask for.
    family : ModelFamily
        Family of the image model.
    is_class_token_included : bool
        Whether the layers have a class token, which is then their global feature.
    is_head_included : bool
        Whether the model pools the last layer with a head of its own, whose vector is neither the average of a feature
        map nor the class token.
    is_joint_space_included : bool
        Whether images are also embedded into a joint space with texts.
    """

    settings: FeatureSettings
    family: ModelFamily
    is_class_token_included: bool
    is_head_included: bool
    is_joint_space_included: bool

    @property
    def last_type(self) -> type[LayerFeatures[torch.Tensor]]:
        """
        Type of the features of the last layer.

        Returns
        -------
        type[LayerFeatures[torch.Tensor]]
            Type holding its arrays.
        """
        return self._layer_type(is_head_used=self.is_head_included)

    @property
    def layer_types(self) -> dict[int, type[LayerFeatures[torch.Tensor]]]:
        """
        Types of the features of the requested intermediate layers.

        Returns
        -------
        dict[int, type[LayerFeatures[torch.Tensor]]]
            Type holding the arrays of each layer, by its number in the settings.
        """
        layer_type: type[LayerFeatures[torch.Tensor]] = self._layer_type(is_head_used=False)
        return dict.fromkeys(self.settings.layers, layer_type)

    @property
    def tensors(self) -> tuple[ModelTensor, ...]:
        """
        Tensors the image model returns, in their order.

        Returns
        -------
        tuple[ModelTensor, ...]
            Arrays of the last layer, those of each requested layer, then the embedding of a joint image-text model.
        """
        embedding: tuple[ModelTensor, ...] = (
            (ModelTensor(TensorKind.EMBEDDING),) if self.is_joint_space_included else ()
        )
        return (
            *(ModelTensor(kind) for kind in self.last_type.KINDS),
            *(ModelTensor(kind, layer) for layer, held in self.layer_types.items() for kind in held.KINDS),
            *embedding,
        )

    def arrange[ValueT: (Float32Array, torch.Tensor)](
        self, values: Mapping[ModelTensor, ValueT]
    ) -> ImageFeatures[ValueT]:
        """
        Arrange the tensors of the image model by their meaning.

        Parameters
        ----------
        values : Mapping[ModelTensor, ValueT]
            Array of each of ``tensors``.

        Returns
        -------
        ImageFeatures[ValueT]
            Features of the images; ``JointImageFeatures`` for a joint image-text model.
        """
        if self.is_joint_space_included:
            return JointImageFeatures.from_model_tensors(values, self.last_type, self.layer_types)
        return ImageFeatures.from_model_tensors(values, self.last_type, self.layer_types)

    def _layer_type(self, is_head_used: bool) -> type[LayerFeatures[torch.Tensor]]:
        if not self.settings.is_local_included:
            return GlobalOnlyFeatures
        is_vector_added: bool = is_head_used or self.settings.is_l2_normalized
        match self.family:
            case ModelFamily.CNN:
                return PooledCnnFeatures if is_vector_added else CnnFeatures
            case ModelFamily.VISION_TRANSFORMER:
                is_class_token_held: bool = self.is_class_token_included and not is_vector_added
                return ClassTokenFeatures if is_class_token_held else PooledTokenFeatures
