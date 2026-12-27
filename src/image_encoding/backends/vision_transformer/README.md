# vision_transformer

## Overview

ViT, DINOv2 (with or without registers) and DINOv3 of `transformers`. The class token is global, the patch tokens are local, and register tokens are left out.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `VisionTransformerParameters`, which loads a checkpoint. |
| [architecture.py](./architecture.py) | `VisionTransformerArchitecture`, the models a checkpoint may hold. |
| [model.py](./model.py) | `VisionTransformerImageModel`, the model with its token layout. |
| [weights.py](./weights.py) | `VISION_TRANSFORMER_WEIGHTS`, the pinned checkpoints. |
