from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar, override

import torch

from ...features import FeatureKind, FeatureLayout, FeatureOutput, GlobalPooling
from .input import ImageModelInput
from .layer_output import LayerOutput
from .output import ImageModelOutput


class ImageModel(torch.nn.Module, ABC):
    """
    The image side of a checkpoint: a module from preprocessed images to the features the settings ask for.

    This is the module PyTorch runs and the one exported to ONNX, so every runtime returns the same features. A backend
    implements the network in ``_run``; the choice of layers, pooling and L2 normalization happen here for all of them,
    and outputs are float32. Layers are numbered from ``0``, the input of the first block, to ``layer_count - 1``, the
    output of the last.

    Attributes
    ----------
    INPUTS : tuple[ImageModelInput, ...]
        Image processor arrays the network reads.
    IS_GRID_SHARED : bool
        Whether every image of a batch has the same grid. Otherwise local features have no common shape, and the model
        cannot be exported to ONNX.
    """

    INPUTS: ClassVar[tuple[ImageModelInput, ...]] = (ImageModelInput.PIXEL_VALUES,)
    IS_GRID_SHARED: ClassVar[bool] = True

    def __init__(self, layout: FeatureLayout, layer_count: int) -> None:
        """
        Parameters
        ----------
        layout : FeatureLayout
            Features to return.
        layer_count : int
            Number of layers that can be requested: the input of the first block plus one per block (transformer block
            or CNN stage).

        Raises
        ------
        IndexError
            If a requested layer is out of range for the model.
        ValueError
            If local features are requested of a model whose images have grids of different shapes.
        """
        if layout.extraction.is_local_included and not self.IS_GRID_SHARED:
            raise ValueError(
                "every image of this checkpoint has its own patch grid; set features.is_local_included to false."
            )
        for layer in layout.extraction.layers:
            if not -layer_count <= layer < layer_count:
                raise IndexError(
                    f"layer {layer} is out of range for a model of {layer_count} layers "
                    + f"(valid: {-layer_count} to {layer_count - 1})."
                )
        super().__init__()
        self._layout: FeatureLayout = layout
        self._outputs: tuple[FeatureOutput, ...] = layout.outputs
        self._layer_indices: tuple[int, ...] = tuple(layer % layer_count for layer in layout.extraction.layers)

    @property
    def input_names(self) -> tuple[str, ...]:
        """
        Arrays of the image processor the model takes, as named in exported models.

        Returns
        -------
        tuple[str, ...]
            Input names, in the order of ``INPUTS``.
        """
        return tuple(name.value for name in self.INPUTS)

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the outputs, as in exported models.

        Returns
        -------
        tuple[str, ...]
            Output names, in output order.
        """
        return tuple(output.name for output in self._outputs)

    @override
    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        spatial_shapes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """
        Encode a batch of preprocessed images.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed images, shape (B, 3, H, W), or flattened patches for SigLIP 2 NaFlex.
        pixel_attention_mask : torch.Tensor | None
            Mask of the padded patches, shape (B, N); only for SigLIP 2 NaFlex.
        spatial_shapes : torch.Tensor | None
            Patch grid of each image, shape (B, 2); only for SigLIP 2 NaFlex.

        Returns
        -------
        tuple[torch.Tensor, ...]
            Float32 arrays, one per output of the layout and in their order.
        """
        arrays: dict[ImageModelInput, torch.Tensor | None] = {
            ImageModelInput.PIXEL_VALUES: pixel_values,
            ImageModelInput.PIXEL_ATTENTION_MASK: pixel_attention_mask,
            ImageModelInput.SPATIAL_SHAPES: spatial_shapes,
        }
        inputs: dict[ImageModelInput, torch.Tensor] = {
            name: values for name, values in arrays.items() if values is not None
        }
        result: ImageModelOutput = self._run(inputs, self._layer_indices)
        layers: dict[int, LayerOutput] = dict(zip(self._layout.extraction.layers, result.layers, strict=True))
        return tuple(self._feature(output, result, layers) for output in self._outputs)

    @abstractmethod
    def _run(self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]) -> ImageModelOutput:
        """
        Run the network on every array of ``INPUTS``, returning the layers of the indices given, each in
        ``[0, layer_count)``.
        """

    def _feature(
        self, output: FeatureOutput, result: ImageModelOutput, layers: Mapping[int, LayerOutput]
    ) -> torch.Tensor:
        layer: LayerOutput = result.last if output.layer is None else layers[output.layer]
        match output.kind:
            case FeatureKind.FEATURE_MAP | FeatureKind.CLASS_TOKEN | FeatureKind.PATCH_TOKENS:
                return layer.tensors()[output.kind].float()
            case FeatureKind.EMBEDDING:
                return self._scaled(result.heads[FeatureKind.EMBEDDING].float())
            case FeatureKind.GLOBAL_FEATURE:
                if output.layer is None and self._layout.last_pooling is GlobalPooling.HEAD:
                    return self._scaled(result.heads[FeatureKind.GLOBAL_FEATURE].float())
                pooling: GlobalPooling = (
                    self._layout.last_pooling if output.layer is None else self._layout.extraction.layer_global_pooling
                )
                return self._scaled(self._pooled(layer, pooling))

    def _pooled(self, layer: LayerOutput, pooling: GlobalPooling) -> torch.Tensor:
        match pooling:
            case GlobalPooling.HEAD:
                raise ValueError("only the last layer has the head of the model.")
            case GlobalPooling.CLASS_TOKEN:
                return layer.tensors()[FeatureKind.CLASS_TOKEN].float()
            case GlobalPooling.MEAN:
                return layer.mean()
            case GlobalPooling.MAX:
                return layer.maximum()
            case GlobalPooling.GENERALIZED_MEAN:
                return layer.generalized_mean(self._layout.extraction.generalized_mean_power)

    def _scaled(self, features: torch.Tensor) -> torch.Tensor:
        is_scaled: bool = self._layout.extraction.is_l2_normalized
        return torch.nn.functional.normalize(features, dim=-1) if is_scaled else features
