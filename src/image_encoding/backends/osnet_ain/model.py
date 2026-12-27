from collections.abc import Mapping
from typing import ClassVar, override

import torch

from ..model import ImageModel
from ..model_io import ImageModelInput, ImageModelOutput
from .convolution_layer import ConvolutionLayer
from .omni_scale_block import OmniScaleBlock


class OsnetAinImageModel(ImageModel):
    """
    OSNet-AIN x1.0, an omni-scale CNN with instance normalization where architecture search placed it.

    The head is the 512-dimensional vector the authors evaluate: the averaged last feature map through a linear layer,
    batch normalization and ReLU. There is no further BN neck. The layers are the stem and the output of every stage,
    ``conv2`` to ``conv5``. Parameter names are those of the authors' checkpoints.
    """

    HEAD_SIZE: ClassVar[int] = 512
    CLASSIFIER_PREFIX: ClassVar[str] = "classifier."

    def __init__(self) -> None:
        super().__init__()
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
            torch.nn.Linear(512, self.HEAD_SIZE), torch.nn.BatchNorm1d(self.HEAD_SIZE), torch.nn.ReLU()
        )

    @classmethod
    def from_state(cls, state: Mapping[str, torch.Tensor]) -> "OsnetAinImageModel":
        """
        Build the network from a training checkpoint, whose identity classifier is dropped.

        Parameters
        ----------
        state : Mapping[str, torch.Tensor]
            Parameters by name.

        Returns
        -------
        OsnetAinImageModel
            Network with every parameter loaded.

        Raises
        ------
        RuntimeError
            If the parameters are not those of OSNet-AIN x1.0.
        """
        model: OsnetAinImageModel = cls()
        model.load_state_dict(
            {name: values for name, values in state.items() if not name.startswith(cls.CLASSIFIER_PREFIX)}
        )
        return model

    @property
    @override
    def layer_count(self) -> int:
        return 5

    @override
    def forward(self, inputs: Mapping[ImageModelInput, torch.Tensor], layers: tuple[int, ...]) -> ImageModelOutput:
        stem: torch.Tensor = self.maxpool(self.conv1(inputs[ImageModelInput.PIXEL_VALUES]))
        second: torch.Tensor = self.conv2(stem)
        third: torch.Tensor = self.conv3(self.pool2(second))
        fourth: torch.Tensor = self.conv4(self.pool3(third))
        fifth: torch.Tensor = self.conv5(fourth)
        head: torch.Tensor = self.fc(fifth.mean(dim=(2, 3)))
        return ImageModelOutput.of_feature_maps((stem, second, third, fourth, fifth), layers, head)
