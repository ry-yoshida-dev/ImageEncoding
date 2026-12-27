# convnext

## Overview

ConvNeXt and ConvNeXt V2 of `transformers`. Layer 0 is the stem and the others are the stages.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `ConvnextCheckpointLoader`, which loads a checkpoint. |
| [weights.py](./weights.py) | `CONVNEXT_WEIGHTS`, the pinned checkpoints. |
