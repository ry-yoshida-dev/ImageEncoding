from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from array_type import Float32Array

from .layers import LayerFeatures
from .model_tensor import ModelTensor


@dataclass(frozen=True, eq=False)
class ImageFeatures[ArrayT: (Float32Array, torch.Tensor)]:
    """
    Features of a sequence of images, one row per image in the order given.

    ``ImageFeatures[Float32Array]`` holds NumPy arrays on the host, and ``ImageFeatures[torch.Tensor]`` float32 tensors
    on the device the model returned them on, for pipelines whose next stage runs there. ``global_feature`` and
    ``local_feature`` are those of the last layer; ``last`` holds the arrays they come from, a feature map for a CNN and
    tokens for a Vision Transformer.

    Attributes
    ----------
    last : LayerFeatures[ArrayT]
        Features of the last layer, in the type of the family of the model.
    layers : Mapping[int, LayerFeatures[ArrayT]]
        Features of the requested intermediate layers, by the number the settings give them and in their order.
    """

    last: LayerFeatures[ArrayT]
    layers: Mapping[int, LayerFeatures[ArrayT]]

    @property
    def global_feature(self) -> ArrayT:
        """
        One vector per image, of the last layer.

        Returns
        -------
        ArrayT
            Global features, shape (B, D).
        """
        return self.last.global_feature

    @property
    def local_feature(self) -> ArrayT:
        """
        Features of each location, of the last layer, in the shape of the family.

        Returns
        -------
        ArrayT
            Feature map of a CNN, shape (B, C, h, w), or patch tokens of a Vision Transformer, shape (B, N, D).

        Raises
        ------
        ValueError
            If the settings leave local features out.
        """
        return self.last.local_feature

    @property
    def local_feature_map(self) -> ArrayT:
        """
        Features of each location on the image grid, of the last layer, in one shape for every family.

        Returns
        -------
        ArrayT
            Local features, channel first, shape (B, D, h, w).

        Raises
        ------
        ValueError
            If the settings leave local features out.
        """
        return self.last.local_feature_map

    @property
    def embedding(self) -> ArrayT:
        """
        Image embeddings in the joint image-text space, comparable with ``TextEncoder`` embeddings.

        Returns
        -------
        ArrayT
            Embeddings, shape (B, E).

        Raises
        ------
        ValueError
            If the model has no such space; only ``JointImageFeatures`` hold embeddings.
        """
        raise ValueError("the image model has no joint image-text space.")

    @property
    def image_count(self) -> int:
        """
        Number of images.

        Returns
        -------
        int
            Rows of every array.
        """
        return int(self.global_feature.shape[0])

    def layer(self, layer: int) -> LayerFeatures[ArrayT]:
        """
        Features of one requested layer.

        Parameters
        ----------
        layer : int
            The layer, numbered as in ``FeatureSettings.layers``.

        Returns
        -------
        LayerFeatures[ArrayT]
            Features of that layer.

        Raises
        ------
        KeyError
            If the layer was not requested.
        """
        if layer not in self.layers:
            raise KeyError(f"layer {layer} was not requested. requested: {list(self.layers)}")
        return self.layers[layer]

    def to_model_tensors(self) -> dict[ModelTensor, ArrayT]:
        """
        Every array by the model tensor it was read from.

        Returns
        -------
        dict[ModelTensor, ArrayT]
            Arrays of the last layer, those of each requested layer, then the embedding of a joint image-text model.
        """
        tensors: dict[ModelTensor, ArrayT] = {
            ModelTensor(kind): values for kind, values in self.last.to_model_tensors().items()
        }
        for layer, features in self.layers.items():
            tensors.update({ModelTensor(kind, layer): values for kind, values in features.to_model_tensors().items()})
        tensors.update(self._image_tensors())
        return tensors

    def _image_tensors(self) -> dict[ModelTensor, ArrayT]:
        """
        Arrays that belong to the images and to no layer; none unless the model embeds images.
        """
        return {}

    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[ModelTensor, ValueT],
        last_type: type[LayerFeatures[torch.Tensor]],
        layer_types: Mapping[int, type[LayerFeatures[torch.Tensor]]],
    ) -> "ImageFeatures[ValueT]":
        """
        Arrange the tensors of an image model.

        Parameters
        ----------
        values : Mapping[ModelTensor, ValueT]
            Array of every tensor the model returns.
        last_type : type[LayerFeatures[torch.Tensor]]
            Type of the features of the last layer.
        layer_types : Mapping[int, type[LayerFeatures[torch.Tensor]]]
            Type of the features of each requested layer.

        Returns
        -------
        ImageFeatures[ValueT]
            The same arrays by their meaning.

        Raises
        ------
        KeyError
            If a tensor is missing.
        """
        return ImageFeatures(
            last=last_type.from_model_tensors({kind: values[ModelTensor(kind)] for kind in last_type.KINDS}),
            layers={
                layer: layer_type.from_model_tensors(
                    {kind: values[ModelTensor(kind, layer)] for kind in layer_type.KINDS}
                )
                for layer, layer_type in layer_types.items()
            },
        )

    @staticmethod
    def concatenate(parts: "Sequence[ImageFeatures[torch.Tensor]]") -> "ImageFeatures[torch.Tensor]":
        """
        Join the features of consecutive batches of images, on their device.

        Parameters
        ----------
        parts : Sequence[ImageFeatures[torch.Tensor]]
            Features of each batch, in order and of the same settings.

        Returns
        -------
        ImageFeatures[torch.Tensor]
            Features of every image.

        Raises
        ------
        ValueError
            If ``parts`` is empty or holds different features.
        """
        if not parts:
            raise ValueError("parts must not be empty.")
        batches: list[dict[ModelTensor, torch.Tensor]] = [part.to_model_tensors() for part in parts]
        if any(batch.keys() != batches[0].keys() for batch in batches):
            raise ValueError("parts must hold the same features.")
        return parts[0]._with_values({output: torch.cat([batch[output] for batch in batches]) for output in batches[0]})

    def cpu(self: "ImageFeatures[torch.Tensor]") -> "ImageFeatures[torch.Tensor]":
        """
        Copy the features to the host as tensors.

        Returns
        -------
        ImageFeatures[torch.Tensor]
            The same features on the CPU.
        """
        return self._with_values({output: values.cpu() for output, values in self.to_model_tensors().items()})

    def to_numpy(self: "ImageFeatures[torch.Tensor]") -> "ImageFeatures[Float32Array]":
        """
        Copy the features to the host as NumPy arrays.

        Returns
        -------
        ImageFeatures[Float32Array]
            The same features as float32 arrays.
        """
        arrays: dict[ModelTensor, Float32Array] = {
            output: values.cpu().numpy() for output, values in self.to_model_tensors().items()
        }
        return self._with_values(arrays)

    def _with_values[ValueT: (Float32Array, torch.Tensor)](
        self: "ImageFeatures[torch.Tensor]", values: Mapping[ModelTensor, ValueT]
    ) -> "ImageFeatures[ValueT]":
        """
        Features of the same types, holding other arrays.
        """
        return type(self).from_model_tensors(
            values, type(self.last), {layer: type(features) for layer, features in self.layers.items()}
        )
