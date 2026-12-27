from collections import OrderedDict

import torch


class ConvolutionLayer(torch.nn.Sequential):
    """
    A convolution with batch or instance normalization and ReLU, with the parameter names of the authors' checkpoints
    (``conv``, ``bn``).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 1,
        stride: int = 1,
        is_instance_normalized: bool = False,
        is_activated: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        in_channels : int
            Channels of the input.
        out_channels : int
            Channels of the output.
        kernel_size : int
            Side of the kernel; the padding keeps the size.
        stride : int
            Step of the kernel.
        is_instance_normalized : bool
            Whether the output is normalized per image, which removes its style, instead of by batch statistics.
        is_activated : bool
            Whether ReLU follows.
        """
        layers: OrderedDict[str, torch.nn.Module] = OrderedDict()
        layers["conv"] = torch.nn.Conv2d(
            in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2, bias=False
        )
        layers["bn"] = (
            torch.nn.InstanceNorm2d(out_channels, affine=True)
            if is_instance_normalized
            else torch.nn.BatchNorm2d(out_channels)
        )
        if is_activated:
            layers["relu"] = torch.nn.ReLU()
        super().__init__(layers)
