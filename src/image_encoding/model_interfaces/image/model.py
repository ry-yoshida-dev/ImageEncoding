from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar, override

import torch

from ...features import ModelTensor, TensorKind, TensorLayout
from .input import ImageModelInput
from .layers_and_heads import LayersAndHeads
from .model_layer import ModelLayer


class ImageModel(torch.nn.Module, ABC):
    """
    The image side of a checkpoint: a module from preprocessed images to the features the settings ask for.

    This is the module PyTorch runs and the one exported to ONNX, so every runtime returns the same features. A backend
    implements the network in ``_run``; the choice of layers and L2 normalization happens here for all of them,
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

    def __init__(self, layout: TensorLayout, layer_count: int) -> None:
        """
        Parameters
        ----------
        layout : TensorLayout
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
        if layout.settings.is_local_included and not self.IS_GRID_SHARED:
            raise ValueError(
                "every image of this checkpoint has its own patch grid; set features.is_local_included to false."
            )
        for layer in layout.settings.layers:
            if not -layer_count <= layer < layer_count:
                raise IndexError(
                    f"layer {layer} is out of range for a model of {layer_count} layers "
                    + f"(valid: {-layer_count} to {layer_count - 1})."
                )
        super().__init__()
        self._layout: TensorLayout = layout
        self._tensors: tuple[ModelTensor, ...] = layout.tensors
        self._layer_indices: tuple[int, ...] = tuple(layer % layer_count for layer in layout.settings.layers)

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
        return tuple(tensor.name for tensor in self._tensors)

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
            Float32 arrays, one per tensor of the layout and in their order.
        """
        arrays: dict[ImageModelInput, torch.Tensor | None] = {
            ImageModelInput.PIXEL_VALUES: pixel_values,
            ImageModelInput.PIXEL_ATTENTION_MASK: pixel_attention_mask,
            ImageModelInput.SPATIAL_SHAPES: spatial_shapes,
        }
        inputs: dict[ImageModelInput, torch.Tensor] = {
            name: values for name, values in arrays.items() if values is not None
        }
        network: LayersAndHeads = self._run(inputs, self._layer_indices)
        layers: dict[int, ModelLayer] = dict(zip(self._layout.settings.layers, network.layers, strict=True))
        return tuple(self._tensor(tensor, network, layers) for tensor in self._tensors)

    @abstractmethod
    def _run(self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]) -> LayersAndHeads:
        """
        Run the network on every array of ``INPUTS``, returning the layers of the indices given, each in
        ``[0, layer_count)``.
        """

    def _tensor(self, tensor: ModelTensor, network: LayersAndHeads, layers: Mapping[int, ModelLayer]) -> torch.Tensor:
        layer: ModelLayer = network.last if tensor.layer is None else layers[tensor.layer]
        match tensor.kind:
            case TensorKind.FEATURE_MAP | TensorKind.CLASS_TOKEN | TensorKind.PATCH_TOKENS:
                return layer.tensors()[tensor.kind].float()
            case TensorKind.EMBEDDING:
                return self._scaled(network.heads[TensorKind.EMBEDDING].float())
            case TensorKind.GLOBAL_FEATURE:
                if tensor.layer is None and self._layout.is_head_included:
                    return self._scaled(network.heads[TensorKind.GLOBAL_FEATURE].float())
                return self._scaled(layer.global_feature())

    def _scaled(self, features: torch.Tensor) -> torch.Tensor:
        is_scaled: bool = self._layout.settings.is_l2_normalized
        return torch.nn.functional.normalize(features, dim=-1) if is_scaled else features
