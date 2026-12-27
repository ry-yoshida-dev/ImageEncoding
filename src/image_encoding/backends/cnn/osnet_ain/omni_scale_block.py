from typing import ClassVar, override

import torch

from .channel_gate import ChannelGate
from .convolution_layer import ConvolutionLayer
from .light_stream import LightStream


class OmniScaleBlock(torch.nn.Module):
    """
    Residual block of OSNet: streams of growing receptive field, summed under one channel gate.

    In the instance-normalized form the residual is normalized per image, inside the addition, which is what makes
    OSNet-AIN carry over to cameras it was not trained on. Parameter names are those of the authors' checkpoints.
    """

    STREAM_COUNT: ClassVar[int] = 4
    REDUCTION: ClassVar[int] = 4
    NORMALIZATION_NAME: ClassVar[str] = "IN"

    def __init__(self, in_channels: int, out_channels: int, is_instance_normalized: bool) -> None:
        """
        Parameters
        ----------
        in_channels : int
            Channels of the input.
        out_channels : int
            Channels of the output.
        is_instance_normalized : bool
            Whether the residual is instance-normalized instead of batch-normalized.
        """
        super().__init__()
        channels: int = out_channels // self.REDUCTION
        self.conv1: ConvolutionLayer = ConvolutionLayer(in_channels, channels)
        self.conv2: torch.nn.ModuleList = torch.nn.ModuleList(
            LightStream(channels, depth) for depth in range(1, self.STREAM_COUNT + 1)
        )
        self.gate: ChannelGate = ChannelGate(channels)
        self.conv3: torch.nn.Module
        normalization: torch.nn.Module
        if is_instance_normalized:
            self.conv3 = torch.nn.Sequential()
            self.conv3.add_module("conv", torch.nn.Conv2d(channels, out_channels, 1, bias=False))
            normalization = torch.nn.InstanceNorm2d(out_channels, affine=True)
        else:
            self.conv3 = ConvolutionLayer(channels, out_channels, is_activated=False)
            normalization = torch.nn.Identity()
        self.add_module(self.NORMALIZATION_NAME, normalization)
        self.downsample: torch.nn.Module = (
            torch.nn.Identity()
            if in_channels == out_channels
            else ConvolutionLayer(in_channels, out_channels, is_activated=False)
        )

    @override
    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        """
        Map a feature map of shape (B, in_channels, h, w) to one of shape (B, out_channels, h, w).
        """
        reduced: torch.Tensor = self.conv1(feature_map)
        gated: list[torch.Tensor] = [self.gate(stream(reduced)) for stream in self.conv2]
        residual: torch.Tensor = self.get_submodule(self.NORMALIZATION_NAME)(self.conv3(torch.stack(gated).sum(dim=0)))
        return torch.relu(residual + self.downsample(feature_map))
