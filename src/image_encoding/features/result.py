from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from array_type import Float32Array

from .kind import FeatureKind
from .layer_result import LayerFeatures
from .output import FeatureOutput


@dataclass(frozen=True, eq=False)
class ImageFeatures[ArrayT: (Float32Array, torch.Tensor)]:
    """
    Features of a sequence of images, one row per image in the order given.

    ``ImageFeatures[Float32Array]`` holds NumPy arrays on the host, and ``ImageFeatures[torch.Tensor]`` float32 tensors
    on the device the model returned them on, for pipelines whose next stage runs there.

    Attributes
    ----------
    global_feature : ArrayT
        Global features of the last layer, shape (B, D), pooled as the settings say.
    local_feature : ArrayT | None
        Local features of the last layer on the image grid, channel first, shape (B, D, h, w); None when the settings
        leave local features out.
    embedding : ArrayT | None
        Image embeddings in the joint image-text space, shape (B, E), comparable with ``TextEncoder`` embeddings;
        None for backends without a text model.
    layers : tuple[LayerFeatures[ArrayT], ...]
        Features of the requested intermediate layers, in the order the settings list them.
    """

    global_feature: ArrayT
    local_feature: ArrayT | None
    embedding: ArrayT | None
    layers: tuple[LayerFeatures[ArrayT], ...]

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
            The layer, numbered as in ``FeatureExtraction.layers``.

        Returns
        -------
        LayerFeatures[ArrayT]
            Features of that layer.

        Raises
        ------
        KeyError
            If the layer was not requested.
        """
        for features in self.layers:
            if features.layer == layer:
                return features
        raise KeyError(f"layer {layer} was not requested. requested: {[features.layer for features in self.layers]}")

    def to_outputs(self) -> dict[FeatureOutput, ArrayT]:
        """
        Every array by the model output it was read from.

        Returns
        -------
        dict[FeatureOutput, ArrayT]
            Arrays of the last layer, then those of each requested layer.
        """
        optional: dict[FeatureOutput, ArrayT | None] = {
            FeatureOutput(FeatureKind.GLOBAL_FEATURE): self.global_feature,
            FeatureOutput(FeatureKind.LOCAL_FEATURE): self.local_feature,
            FeatureOutput(FeatureKind.EMBEDDING): self.embedding,
        }
        for features in self.layers:
            optional[FeatureOutput(FeatureKind.GLOBAL_FEATURE, features.layer)] = features.global_feature
            optional[FeatureOutput(FeatureKind.LOCAL_FEATURE, features.layer)] = features.local_feature
        return {output: values for output, values in optional.items() if values is not None}

    @staticmethod
    def from_outputs[ValueT: (Float32Array, torch.Tensor)](
        values: Mapping[FeatureOutput, ValueT],
    ) -> "ImageFeatures[ValueT]":
        """
        Arrange the outputs of an image encoder.

        Parameters
        ----------
        values : Mapping[FeatureOutput, ValueT]
            Array of every output of ``FeatureExtraction.outputs``.

        Returns
        -------
        ImageFeatures[ValueT]
            The same arrays by their role.

        Raises
        ------
        KeyError
            If there is no global feature.
        """
        return ImageFeatures(
            global_feature=values[FeatureOutput(FeatureKind.GLOBAL_FEATURE)],
            local_feature=values.get(FeatureOutput(FeatureKind.LOCAL_FEATURE)),
            embedding=values.get(FeatureOutput(FeatureKind.EMBEDDING)),
            layers=tuple(
                LayerFeatures(
                    layer=output.layer,
                    global_feature=pooled,
                    local_feature=values.get(FeatureOutput(FeatureKind.LOCAL_FEATURE, output.layer)),
                )
                for output, pooled in values.items()
                if output.layer is not None and output.kind is FeatureKind.GLOBAL_FEATURE
            ),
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
        batches: list[dict[FeatureOutput, torch.Tensor]] = [part.to_outputs() for part in parts]
        if any(batch.keys() != batches[0].keys() for batch in batches):
            raise ValueError("parts must hold the same features.")
        return ImageFeatures.from_outputs(
            {output: torch.cat([batch[output] for batch in batches]) for output in batches[0]}
        )

    def cpu(self: "ImageFeatures[torch.Tensor]") -> "ImageFeatures[torch.Tensor]":
        """
        Copy the features to the host as tensors.

        Returns
        -------
        ImageFeatures[torch.Tensor]
            The same features on the CPU.
        """
        return ImageFeatures.from_outputs({output: values.cpu() for output, values in self.to_outputs().items()})

    def to_numpy(self: "ImageFeatures[torch.Tensor]") -> "ImageFeatures[Float32Array]":
        """
        Copy the features to the host as NumPy arrays.

        Returns
        -------
        ImageFeatures[Float32Array]
            The same features as float32 arrays.
        """
        arrays: dict[FeatureOutput, Float32Array] = {
            output: values.cpu().numpy() for output, values in self.to_outputs().items()
        }
        return ImageFeatures.from_outputs(arrays)
