from typing import ClassVar, override

import torch


class ChannelGate(torch.nn.Module):
    """
    Weights the channels of a feature map by their averages over the image, through a small bottleneck.

    One gate is shared by the streams of a block, which is how the block chooses among scales per channel.
    """

    REDUCTION: ClassVar[int] = 16

    def __init__(self, channels: int) -> None:
        """
        Parameters
        ----------
        channels : int
            Channels of the feature map.
        """
        super().__init__()
        self.fc1: torch.nn.Conv2d = torch.nn.Conv2d(channels, channels // self.REDUCTION, 1)
        self.fc2: torch.nn.Conv2d = torch.nn.Conv2d(channels // self.REDUCTION, channels, 1)

    @override
    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """
        Scale the channels of a feature map of shape (B, C, h, w), keeping its shape.
        """
        average: torch.Tensor = feature_map.mean(dim=(2, 3), keepdim=True)
        return feature_map * torch.sigmoid(self.fc2(torch.relu(self.fc1(average))))
