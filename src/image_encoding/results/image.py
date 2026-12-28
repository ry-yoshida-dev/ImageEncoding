from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

import torch
from array_type import Float32Array

from .layers import GlobalOnlyFeatures, LayerFeatures


@dataclass(frozen=True, eq=False)
class ImageFeatures[ArrayT: (Float32Array, torch.Tensor)]:
    """
    Features of a sequence of images, one row per image in the order given.

    ``ImageFeatures[Float32Array]`` holds NumPy arrays on the host, and ``ImageFeatures[torch.Tensor]`` float32 tensors
    on the device the model returned them on, for pipelines whose next stage runs there. ``last`` holds the
    arrays of the last layer, a feature map for a CNN and tokens for a Vision Transformer.

    Attributes
    ----------
    EMBEDDING_NAME : str
        Name of the embedding among the model tensors. It is not ``embedding`` because PyTorch gives that name to values
        of its own when it exports to ONNX.
    last : LayerFeatures[ArrayT]
        Features of the last layer, in the type of the family of the model.
    layers : Mapping[int, LayerFeatures[ArrayT]]
        Features of the requested intermediate layers, by the number the settings give them and in their order.
    embedding : ArrayT | None
        Output of the head of the model, shape (B, E), which ``global_feature`` returns; None for a model without one.
    """

    EMBEDDING_NAME: ClassVar[str] = "embedding_vector"

    last: LayerFeatures[ArrayT]
    layers: Mapping[int, LayerFeatures[ArrayT]]
    embedding: ArrayT | None = None

    @property
    def global_feature(self) -> ArrayT:
        """
        One vector per image, the one to compare images by.

        It is the output of the head for CLIP, SigLIP and person re-identification, comparable with the embeddings of
        ``TextEncoder`` for the first two, and the vector of the last layer for models without a head.
        ``last.global_feature`` is always that of the last layer, before any head.

        Returns
        -------
        ArrayT
            Global features, shape (B, D).
        """
        return self.last.global_feature if self.embedding is None else self.embedding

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
    def l2_normalized_global_feature(self) -> ArrayT:
        """
        One vector of length 1 per image, as for cosine similarity search.

        Returns
        -------
        ArrayT
            Global features scaled to unit length, shape (B, D).
        """
        return GlobalOnlyFeatures(self.global_feature).l2_normalized_global_feature

    @property
    def image_count(self) -> int:
        """
        Number of images.

        Returns
        -------
        int
            Rows of every array.
        """
        return int(self.last.to_model_tensors()[0].shape[0])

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

    @staticmethod
    def layer_tensor_name(layer: int, name: str) -> str:
        """
        Name of a tensor of an intermediate layer among the model tensors; those of the last layer keep their own.

        Parameters
        ----------
        layer : int
            The layer, numbered as in ``FeatureSettings.layers``.
        name : str
            One of the ``TENSOR_NAMES`` of the features of the layer.

        Returns
        -------
        str
            Such as ``layer_3_patch_tokens``.
        """
        return f"layer_{layer}_{name}"

    def to_model_tensors(self) -> dict[str, ArrayT]:
        """
        Every array by its name as an output of the model.

        Returns
        -------
        dict[str, ArrayT]
            Arrays of the last layer, those of each requested layer, then the embedding, if the model has a head.
        """
        tensors: dict[str, ArrayT] = dict(zip(self.last.TENSOR_NAMES, self.last.to_model_tensors(), strict=True))
        for layer, features in self.layers.items():
            for name, values in zip(features.TENSOR_NAMES, features.to_model_tensors(), strict=True):
                tensors[self.layer_tensor_name(layer, name)] = values
        if self.embedding is not None:
            tensors[self.EMBEDDING_NAME] = self.embedding
        return tensors

    @staticmethod
    def from_model_tensors[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[str, ValueT],
        last_type: type[LayerFeatures[torch.Tensor]],
        layer_types: Mapping[int, type[LayerFeatures[torch.Tensor]]],
    ) -> "ImageFeatures[ValueT]":
        """
        Arrange the tensors of an image model.

        Parameters
        ----------
        values : Mapping[str, ValueT]
            Array of every output of the model, by name.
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
            last=last_type.from_model_tensors([values[name] for name in last_type.TENSOR_NAMES]),
            layers={
                layer: layer_type.from_model_tensors(
                    [values[ImageFeatures.layer_tensor_name(layer, name)] for name in layer_type.TENSOR_NAMES]
                )
                for layer, layer_type in layer_types.items()
            },
            embedding=values.get(ImageFeatures.EMBEDDING_NAME),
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
        batches: list[dict[str, torch.Tensor]] = [part.to_model_tensors() for part in parts]
        if any(batch.keys() != batches[0].keys() for batch in batches):
            raise ValueError("parts must hold the same features.")
        return parts[0]._with_values({output: torch.cat([batch[output] for batch in batches]) for output in batches[0]})

    def select(self: "ImageFeatures[torch.Tensor]", rows: torch.Tensor) -> "ImageFeatures[torch.Tensor]":
        """
        Take the features of some images, in any order.

        Parameters
        ----------
        rows : torch.Tensor
            ``int64`` rows to take, shape (N,), on the device of the features.

        Returns
        -------
        ImageFeatures[torch.Tensor]
            Features of the images at ``rows``, in that order.
        """
        return self._with_values({output: values[rows] for output, values in self.to_model_tensors().items()})

    def cpu(self: "ImageFeatures[torch.Tensor]") -> "ImageFeatures[torch.Tensor]":
        """
        Move the features to the host as tensors.

        Returns
        -------
        ImageFeatures[torch.Tensor]
            The same features on the CPU; those already there are shared, not copied.
        """
        return self._with_values({output: values.cpu() for output, values in self.to_model_tensors().items()})

    def to_numpy(self: "ImageFeatures[torch.Tensor]") -> "ImageFeatures[Float32Array]":
        """
        Copy the features to the host as NumPy arrays.

        Returns
        -------
        ImageFeatures[Float32Array]
            The same features as float32 arrays, which share no memory with the tensors or each other.
        """
        # On the CPU, cpu() copies nothing, and a layer requested twice, such as 12 and -1, is one tensor.
        arrays: dict[str, Float32Array] = {
            output: values.to("cpu", copy=True).numpy() for output, values in self.to_model_tensors().items()
        }
        return self._with_values(arrays)

    def _with_values[ValueT: (Float32Array, torch.Tensor)](
        self: "ImageFeatures[torch.Tensor]", values: Mapping[str, ValueT]
    ) -> "ImageFeatures[ValueT]":
        """
        Features of the same types, holding other arrays.
        """
        return type(self).from_model_tensors(
            values, type(self.last), {layer: type(features) for layer, features in self.layers.items()}
        )
