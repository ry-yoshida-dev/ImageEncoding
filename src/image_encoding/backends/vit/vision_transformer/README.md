# vision_transformer

## Overview

ViT of `transformers`. The class token is global and the patch tokens are local.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `VitCheckpointLoader`, which loads a checkpoint. |
| [model.py](./model.py) | `VitImageModel`, the model with its token layout. |
| [weights.py](./weights.py) | `VIT_WEIGHTS`, the pinned checkpoints. |
