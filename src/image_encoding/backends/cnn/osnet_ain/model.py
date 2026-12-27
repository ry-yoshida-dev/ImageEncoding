from collections.abc import Mapping
from typing import ClassVar, override

import torch

from ....results import TensorLayout
from ..feature_map_model import FeatureMapImageModel
from .convolution_layer import ConvolutionLayer
from .omni_scale_block import OmniScaleBlock


class OsnetAinImageModel(FeatureMapImageModel):
    """
    OSNet-AIN x1.0, an omni-scale CNN with instance normalization where architecture search placed it.

    The embedding is the 512-dimensional vector the authors evaluate: the averaged last feature map through a linear
    layer, batch normalization and ReLU. There is no further BN neck. The layers are the stem and the output of every
    stage, ``conv2`` to ``conv5``. Parameter names are those of the authors' checkpoints.
    """

    EMBEDDING_SIZE: ClassVar[int] = 512
    CLASSIFIER_PREFIX: ClassVar[str] = "classifier."
    LAYER_COUNT: ClassVar[int] = 5

    def __init__(self, layout: TensorLayout) -> None:
        """
        Parameters
        ----------
        layout : TensorLayout
            Features to return.
        """
        super().__init__(layout, self.LAYER_COUNT)
        self.conv1: ConvolutionLayer = ConvolutionLayer(3, 64, kernel_size=7, stride=2, is_instance_normalized=True)
        self.maxpool: torch.nn.MaxPool2d = torch.nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2: torch.nn.Sequential = torch.nn.Sequential(
            OmniScaleBlock(64, 256, is_instance_normalized=True), OmniScaleBlock(256, 256, is_instance_normalized=True)
        )
        self.pool2: torch.nn.Sequential = torch.nn.Sequential(ConvolutionLayer(256, 256), torch.nn.AvgPool2d(2))
        self.conv3: torch.nn.Sequential = torch.nn.Sequential(
            OmniScaleBlock(256, 384, is_instance_normalized=False),
            OmniScaleBlock(384, 384, is_instance_normalized=True),
        )
        self.pool3: torch.nn.Sequential = torch.nn.Sequential(ConvolutionLayer(384, 384), torch.nn.AvgPool2d(2))
        self.conv4: torch.nn.Sequential = torch.nn.Sequential(
            OmniScaleBlock(384, 512, is_instance_normalized=True),
            OmniScaleBlock(512, 512, is_instance_normalized=False),
        )
        self.conv5: ConvolutionLayer = ConvolutionLayer(512, 512)
        self.fc: torch.nn.Sequential = torch.nn.Sequential(
            torch.nn.Linear(512, self.EMBEDDING_SIZE), torch.nn.BatchNorm1d(self.EMBEDDING_SIZE), torch.nn.ReLU()
        )

    @classmethod
    def from_state(cls, state: Mapping[str, torch.Tensor], layout: TensorLayout) -> "OsnetAinImageModel":
        """
        Build the network from a training checkpoint, whose identity classifier is dropped.

        Parameters
        ----------
        state : Mapping[str, torch.Tensor]
            Parameters by name.
        layout : TensorLayout
            Features to return.

        Returns
        -------
        OsnetAinImageModel
            Network with every parameter loaded.

        Raises
        ------
        RuntimeError
            If the parameters are not those of OSNet-AIN x1.0.
        """
        model: OsnetAinImageModel = cls(layout)
        model.load_state_dict(
            {name: values for name, values in state.items() if not name.startswith(cls.CLASSIFIER_PREFIX)}
        )
        return model

    @override
    def _feature_maps_and_embedding(self, pixel_values: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        stem: torch.Tensor = self.maxpool(self.conv1(pixel_values))
        second: torch.Tensor = self.conv2(stem)
        third: torch.Tensor = self.conv3(self.pool2(second))
        fourth: torch.Tensor = self.conv4(self.pool3(third))
        fifth: torch.Tensor = self.conv5(fourth)
        embedding: torch.Tensor = self.fc(fifth.mean(dim=(2, 3)))
        return (stem, second, third, fourth, fifth), embedding
