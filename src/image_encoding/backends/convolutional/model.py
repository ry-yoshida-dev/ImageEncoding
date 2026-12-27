from collections.abc import Mapping
from typing import cast, override

import torch
from transformers import ConvNextModel, ConvNextV2Model, ResNetModel
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndNoAttention

from ..model import ImageModel
from ..model_io import ImageModelInput, ImageModelOutput


class ConvolutionalImageModel(ImageModel):
    """
    A CNN of ``transformers``, whose layers are the feature maps of its stem and of every stage.

    The head is the model's own pooling of the last feature map.
    """

    def __init__(self, model: ResNetModel | ConvNextModel | ConvNextV2Model) -> None:
        """
        Parameters
        ----------
        model : ResNetModel | ConvNextModel | ConvNextV2Model
            Loaded CNN.
        """
        super().__init__()
        self._model: ResNetModel | ConvNextModel | ConvNextV2Model = model
        self._stage_count: int = len(model.encoder.stages)

    @property
    @override
    def layer_count(self) -> int:
        return self._stage_count + 1

    @override
    def forward(self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]) -> ImageModelOutput:
        outputs: BaseModelOutputWithPoolingAndNoAttention = self._model(
            pixel_values=inputs[ImageModelInput.PIXEL_VALUES], output_hidden_states=True
        )
        feature_maps: tuple[torch.Tensor, ...] = cast(tuple[torch.Tensor, ...], outputs.hidden_states)
        pooled: torch.Tensor = cast(torch.Tensor, outputs.pooler_output)
        return ImageModelOutput.of_feature_maps(feature_maps, layers, pooled.flatten(start_dim=1))
