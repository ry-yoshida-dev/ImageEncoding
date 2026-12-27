# resnet

## Overview

ResNet of `transformers`. Layer 0 is the stem and the others are the stages.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `ResnetParameters`, which loads a checkpoint. |
| [architecture.py](./architecture.py) | `ResnetArchitecture`, the models a checkpoint may hold. |
| [weights.py](./weights.py) | `RESNET_WEIGHTS`, the pinned checkpoints. |
