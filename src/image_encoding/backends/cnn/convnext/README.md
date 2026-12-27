# convnext

## Overview

ConvNeXt and ConvNeXt V2 of `transformers`. Layer 0 is the stem and the others are the stages.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `ConvnextParameters`, which loads a checkpoint. |
| [architecture.py](./architecture.py) | `ConvnextArchitecture`, the models a checkpoint may hold. |
| [weights.py](./weights.py) | `CONVNEXT_WEIGHTS`, the pinned checkpoints. |
