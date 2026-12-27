from collections.abc import Mapping
from typing import ClassVar

import torch

from ..backends.model import ImageModel
from ..backends.model_io import ImageModelInput, ImageModelOutput, LayerOutput
from .extraction import FeatureExtraction
from .global_pooling import GlobalPooling
from .kind import FeatureKind
from .output import FeatureOutput


class FeatureExtractor(torch.nn.Module):
    """
    An image model with its feature extraction baked in: a graph from pixels to the features the settings ask for.

    This is the module PyTorch runs and the one exported to ONNX, so every runtime returns the same features. The
    choice of layers, pooling, and L2 normalization happen inside the graph; outputs are float32.
    """

    GENERALIZED_MEAN_MINIMUM: ClassVar[float] = 1e-6

    def __init__(
        self, image_model: ImageModel, extraction: FeatureExtraction, outputs: tuple[FeatureOutput, ...]
    ) -> None:
        """
        Parameters
        ----------
        image_model : ImageModel
            Image model of the checkpoint.
        extraction : FeatureExtraction
            Layers and pooling to bake in.
        outputs : tuple[FeatureOutput, ...]
            Outputs to return, as ``extraction.outputs`` lists them.

        Raises
        ------
        IndexError
            If a requested layer is out of range for the model.
        ValueError
            If local features are requested of a model whose images have grids of different shapes.
        """
        if extraction.is_local_included and not image_model.IS_GRID_SHARED:
            raise ValueError(
                "every image of this checkpoint has its own patch grid; set features.is_local_included to false."
            )
        count: int = image_model.layer_count
        for layer in extraction.layers:
            if not -count <= layer < count:
                raise IndexError(
                    f"layer {layer} is out of range for a model of {count} layers (valid: {-count} to {count - 1})."
                )
        super().__init__()
        self.image_model: ImageModel = image_model
        self._extraction: FeatureExtraction = extraction
        self._outputs: tuple[FeatureOutput, ...] = outputs
        self._layer_indices: tuple[int, ...] = tuple(layer % count for layer in extraction.layers)

    @property
    def input_names(self) -> tuple[str, ...]:
        """
        Arrays of the image processor the graph takes, as named in exported graphs.

        Returns
        -------
        tuple[str, ...]
            Input names, in graph order.
        """
        return tuple(name.value for name in self.image_model.INPUTS)

    @property
    def output_names(self) -> tuple[str, ...]:
        """
        Names of the outputs, as in exported graphs.

        Returns
        -------
        tuple[str, ...]
            Output names, in graph order.
        """
        return tuple(output.name for output in self._outputs)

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
            Float32 features, one per output given to the constructor and in their order.
        """
        arrays: dict[ImageModelInput, torch.Tensor | None] = {
            ImageModelInput.PIXEL_VALUES: pixel_values,
            ImageModelInput.PIXEL_ATTENTION_MASK: pixel_attention_mask,
            ImageModelInput.SPATIAL_SHAPES: spatial_shapes,
        }
        inputs: dict[ImageModelInput, torch.Tensor] = {
            name: values for name, values in arrays.items() if values is not None
        }
        result: ImageModelOutput = self.image_model(inputs, self._layer_indices)
        layers: dict[int, LayerOutput] = dict(zip(self._extraction.layers, result.layers, strict=True))
        return tuple(self._feature(output, result, layers) for output in self._outputs)

    def _feature(
        self, output: FeatureOutput, result: ImageModelOutput, layers: Mapping[int, LayerOutput]
    ) -> torch.Tensor:
        layer: LayerOutput = result.last if output.layer is None else layers[output.layer]
        match output.kind:
            case FeatureKind.LOCAL_FEATURE:
                return layer.grid.float()
            case FeatureKind.EMBEDDING:
                if result.embedding is None:
                    raise ValueError("the image model has no joint image-text space.")
                return self._scaled(result.embedding.float())
            case FeatureKind.GLOBAL_FEATURE:
                if output.layer is None:
                    return self._scaled(self._pooled(layer, self._extraction.global_pooling, result.head))
                return self._scaled(self._pooled(layer, self._extraction.layer_global_pooling, None))

    def _pooled(self, layer: LayerOutput, pooling: GlobalPooling, head: torch.Tensor | None) -> torch.Tensor:
        match pooling:
            case GlobalPooling.HEAD:
                if head is None:
                    raise ValueError("only the last layer has the head of the model.")
                return head.float()
            case GlobalPooling.CLASS_TOKEN:
                if layer.class_token is None:
                    raise ValueError("the image model has no class token.")
                return layer.class_token.float()
            case GlobalPooling.MEAN:
                return self._mean(layer.grid.float(), layer.mask)
            case GlobalPooling.MAX:
                grid: torch.Tensor = layer.grid.float()
                if layer.mask is not None:
                    grid = grid.masked_fill(~layer.mask.unsqueeze(1), -torch.inf)
                return grid.amax(dim=(2, 3))
            case GlobalPooling.GENERALIZED_MEAN:
                power: float = self._extraction.generalized_mean_power
                powered: torch.Tensor = layer.grid.float().clamp(min=self.GENERALIZED_MEAN_MINIMUM).pow(power)
                return self._mean(powered, layer.mask).pow(1.0 / power)

    @staticmethod
    def _mean(grid: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return grid.mean(dim=(2, 3))
        weights: torch.Tensor = mask.unsqueeze(1).to(grid.dtype)
        return (grid * weights).sum(dim=(2, 3)) / weights.sum(dim=(2, 3))

    def _scaled(self, features: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(features, dim=-1) if self._extraction.is_l2_normalized else features
