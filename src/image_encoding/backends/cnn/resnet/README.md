# resnet

## Overview

ResNet of `transformers`. Layer 0 is the stem and the others are the stages.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `ResnetCheckpointLoader`, which loads a checkpoint. |
| [weights.py](./weights.py) | `RESNET_WEIGHTS`, the pinned checkpoints. |
