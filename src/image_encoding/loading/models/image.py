from abc import ABC, abstractmethod
from typing import ClassVar, override

import torch

from ...results import GlobalOnlyFeatures, ImageFeatures, LayerFeatures, TensorLayout


class ImageModel(torch.nn.Module, ABC):
    """
    The image side of a checkpoint: a module from preprocessed images to the features the settings ask for.

    This is the module PyTorch runs and the one exported to ONNX, so every runtime returns the same features. A backend
    implements the network in ``_run``; the choice of layers happens here for all of them, and
    outputs are float32. Layers are numbered from ``0``, the input of the first block, to ``layer_count - 1``, the
    output of the last.

    Attributes
    ----------
    INPUT_NAMES : tuple[str, ...]
        Image processor arrays ``forward`` takes, by the names ``transformers`` and exported models give them.
    IS_GRID_SHARED : bool
        Whether every image of a batch has the same grid. Otherwise local features have no common shape, and the model
        cannot be exported to ONNX.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("pixel_values",)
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
        self._layer_count: int = layer_count
        self._layer_indices: tuple[int, ...] = tuple(layer % layer_count for layer in layout.settings.layers)

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the outputs, as in exported models.

        Returns
        -------
        tuple[str, ...]
            Output names, in output order.
        """
        return self._layout.tensor_names

    @override
    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """
        Encode a batch of preprocessed images.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed images, shape (B, 3, H, W).

        Returns
        -------
        tuple[torch.Tensor, ...]
            Float32 arrays, one per tensor of the layout and in their order.
        """
        return self._outputs(self._run(pixel_values, self._layer_indices))

    @abstractmethod
    def _run(self, pixel_values: torch.Tensor, layers: tuple[int, ...]) -> ImageFeatures[torch.Tensor]:
        """
        Run the network, returning float32 features of the last layer, the output of any head, and the layers of the
        indices given, each in ``[0, layer_count)`` and by its index.
        """

    def _outputs(self, features: ImageFeatures[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """
        Arrays the layout asks for, of the features of a run.
        """
        tensors: dict[str, torch.Tensor] = ImageFeatures(
            last=self._requested(features.last),
            layers={
                layer: self._requested(features.layer(layer % self._layer_count))
                for layer in self._layout.settings.layers
            },
            embedding=features.embedding,
        ).to_model_tensors()
        return tuple(tensors[name] for name in self._layout.tensor_names)

    def _requested(self, layer: LayerFeatures[torch.Tensor]) -> LayerFeatures[torch.Tensor]:
        """
        Leave out the local features of a layer, unless the settings ask for them.
        """
        if self._layout.settings.is_local_included:
            return layer
        # A class token is a view of all tokens of the batch, which would stay in memory as long as the result.
        return GlobalOnlyFeatures(layer.global_feature.clone())
