from collections.abc import Mapping
from dataclasses import dataclass

import torch
from array_type import Float32Array

from ..settings import FeatureSettings
from .image import ImageFeatures
from .layers import GlobalOnlyFeatures, LayerFeatures


@dataclass(frozen=True, kw_only=True)
class TensorLayout:
    """
    Which arrays an image model returns for the features the settings ask for, and the result they are arranged in.

    The image model returns the tensors of ``tensor_names`` and the encoder reads them back with ``arrange``, on any
    runtime.

    Attributes
    ----------
    settings : FeatureSettings
        Features the settings ask for.
    layer_type : type[LayerFeatures[torch.Tensor]]
        Features a layer of the image model holds when local features are asked for.
    is_embedding_included : bool
        Whether the model has a head, whose output is then the global feature of the images.
    """

    settings: FeatureSettings
    layer_type: type[LayerFeatures[torch.Tensor]]
    is_embedding_included: bool

    @property
    def last_type(self) -> type[LayerFeatures[torch.Tensor]]:
        """
        Type of the features of the last layer.

        Returns
        -------
        type[LayerFeatures[torch.Tensor]]
            Type holding its arrays.
        """
        return self.layer_type if self.settings.is_local_included else GlobalOnlyFeatures

    @property
    def layer_types(self) -> dict[int, type[LayerFeatures[torch.Tensor]]]:
        """
        Types of the features of the requested intermediate layers.

        Returns
        -------
        dict[int, type[LayerFeatures[torch.Tensor]]]
            Type holding the arrays of each layer, by its number in the settings.
        """
        return dict.fromkeys(self.settings.layers, self.last_type)

    @property
    def tensor_names(self) -> tuple[str, ...]:
        """
        Names of the tensors the image model returns, in their order.

        Returns
        -------
        tuple[str, ...]
            Names of the arrays of the last layer, those of each requested layer, then the embedding.
        """
        embedding: tuple[str, ...] = (ImageFeatures.EMBEDDING_NAME,) if self.is_embedding_included else ()
        return (
            *self.last_type.TENSOR_NAMES,
            *(
                ImageFeatures.layer_tensor_name(layer, name)
                for layer, held in self.layer_types.items()
                for name in held.TENSOR_NAMES
            ),
            *embedding,
        )

    def arrange[ValueT: (Float32Array, torch.Tensor)](self, values: Mapping[str, ValueT]) -> ImageFeatures[ValueT]:
        """
        Arrange the tensors of the image model by their meaning.

        Parameters
        ----------
        values : Mapping[str, ValueT]
            Array of each of ``tensor_names``.

        Returns
        -------
        ImageFeatures[ValueT]
            Features of the images.
        """
        return ImageFeatures.from_model_tensors(values, self.last_type, self.layer_types)
