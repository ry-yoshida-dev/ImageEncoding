# dino

## Overview

DINOv2 (with or without registers) and DINOv3 of `transformers`. The class token is global, the patch tokens are local, and register tokens are left out.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `DinoParameters`, which loads a checkpoint. |
| [architecture.py](./architecture.py) | `DinoArchitecture`, the models a checkpoint may hold. |
| [model.py](./model.py) | `DinoImageModel`, the model with its token layout. |
| [weights.py](./weights.py) | `DINO_WEIGHTS`, the pinned checkpoints. |
