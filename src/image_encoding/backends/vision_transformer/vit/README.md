# vit

## Overview

ViT of `transformers`. The class token is global and the patch tokens are local.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `VitParameters`, which loads a checkpoint. |
| [architecture.py](./architecture.py) | `VitArchitecture`, the models a checkpoint may hold. |
| [model.py](./model.py) | `VitImageModel`, the model with its token layout. |
| [weights.py](./weights.py) | `VIT_WEIGHTS`, the pinned checkpoints. |
