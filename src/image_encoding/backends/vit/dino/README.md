# dino

## Overview

DINOv2 (with or without registers) and DINOv3 of `transformers`. The class token is global, the patch tokens are local, and register tokens are left out.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `DinoCheckpointLoader`, which loads a checkpoint. |
| [model.py](./model.py) | `DinoImageModel`, the model with its token layout. |
| [weights.py](./weights.py) | `DINO_WEIGHTS`, the pinned checkpoints. |
