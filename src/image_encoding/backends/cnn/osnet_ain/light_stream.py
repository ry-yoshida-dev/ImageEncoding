from collections import OrderedDict
from typing import override

import torch


class LightStream(torch.nn.Module):
    """
    A chain of light 3x3 convolutions (pointwise, then depthwise), whose length sets the scale the stream sees.
    """

    def __init__(self, channels: int, depth: int) -> None:
        """
        Parameters
        ----------
        channels : int
            Channels of the input and output.
        depth : int
            Number of 3x3 convolutions.
        """
        super().__init__()
        self.layers: torch.nn.Sequential = torch.nn.Sequential(
            *(
                torch.nn.Sequential(
                    OrderedDict[str, torch.nn.Module](
                        conv1=torch.nn.Conv2d(channels, channels, 1, bias=False),
                        conv2=torch.nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
                        bn=torch.nn.BatchNorm2d(channels),
                        relu=torch.nn.ReLU(),
                    )
                )
                for _ in range(depth)
            )
        )

    @override
    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """
        Run the convolutions on a feature map of shape (B, C, h, w), keeping its shape.
        """
        output: torch.Tensor = self.layers(feature_map)
        return output
