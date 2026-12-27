from typing import cast, override

import torch
from transformers import ConvNextModel, ConvNextV2Model, ResNetModel
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndNoAttention

from .feature_map_model import FeatureMapImageModel


class TransformersFeatureMapModel(FeatureMapImageModel):
    """
    A CNN of Hugging Face ``transformers``, whose layers are the feature maps of its stem and of every stage.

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
    def _feature_maps_and_head(self, pixel_values: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        outputs: BaseModelOutputWithPoolingAndNoAttention = self._model(
            pixel_values=pixel_values, output_hidden_states=True
        )
        pooled: torch.Tensor = cast(torch.Tensor, outputs.pooler_output)
        return cast(tuple[torch.Tensor, ...], outputs.hidden_states), pooled.flatten(start_dim=1)
