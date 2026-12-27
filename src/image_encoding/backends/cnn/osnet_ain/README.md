# osnet_ain

## Overview

OSNet-AIN x1.0 (Zhou et al., TPAMI 2021), a CNN of 2.2 million parameters for person re-identification on cameras it was not trained on, with the parameter names of Torchreid checkpoints.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `OsnetAinCheckpointLoader`, which loads a checkpoint and fixes the preprocessing. |
| [model.py](./model.py) | `OsnetAinImageModel`, the network. |
| [omni_scale_block.py](./omni_scale_block.py) | `OmniScaleBlock`, its residual block. |
| [light_stream.py](./light_stream.py) | `LightStream`, one scale of the block. |
| [channel_gate.py](./channel_gate.py) | `ChannelGate`, which weighs the scales. |
| [convolution_layer.py](./convolution_layer.py) | `ConvolutionLayer`, a convolution with normalization. |
| [weights.py](./weights.py) | `OSNET_AIN_WEIGHTS`, the pinned checkpoint. |
