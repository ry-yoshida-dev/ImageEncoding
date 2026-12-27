from typing import cast, override

import torch
from transformers import ConvNextModel, ConvNextV2Model, ResNetModel
from transformers.modeling_outputs import BaseModelOutputWithPoolingAndNoAttention

from ...results import TensorLayout
from .feature_map_model import FeatureMapImageModel


class TransformersFeatureMapModel(FeatureMapImageModel):
    """
    A CNN of Hugging Face ``transformers``, whose layers are the feature maps of its stem and of every stage.

    They have no head, so the global feature is the plain average of the last feature map. The layer norm ConvNeXt
    applies to that average is left out.
    """

    def __init__(self, model: ResNetModel | ConvNextModel | ConvNextV2Model, layout: TensorLayout) -> None:
        """
        Parameters
        ----------
        model : ResNetModel | ConvNextModel | ConvNextV2Model
            Loaded CNN.
        layout : TensorLayout
            Features to return.
        """
        super().__init__(layout, layer_count=len(model.encoder.stages) + 1)
        self._model: ResNetModel | ConvNextModel | ConvNextV2Model = model

    @override
    def _feature_maps_and_embedding(
        self, pixel_values: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor | None]:
        outputs: BaseModelOutputWithPoolingAndNoAttention = self._model(
            pixel_values=pixel_values, output_hidden_states=True
        )
        return cast(tuple[torch.Tensor, ...], outputs.hidden_states), None
