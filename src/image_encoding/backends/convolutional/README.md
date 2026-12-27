# convolutional

## Overview

ResNet, ConvNeXt and ConvNeXt V2 of `transformers`. Layer 0 is the stem and the others are the stages; each is a feature map.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `ConvolutionalParameters`, which loads a checkpoint. |
| [architecture.py](./architecture.py) | `ConvolutionalArchitecture`, the models a checkpoint may hold. |
| [model.py](./model.py) | `ConvolutionalImageModel`, the feature maps and their pooling. |
| [weights.py](./weights.py) | `CONVOLUTIONAL_WEIGHTS`, the pinned checkpoints. |
