# backends

## Overview

The implementations `EncoderSettings` chooses from with `backend`: one folder per model series, under the family of the series.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `EncoderBackend`, the model series to choose from, each with what loads its checkpoints. |
| [cnn/](./cnn/README.md) | CNNs, whose layers are feature maps: `resnet`, `convnext`, `osnet_ain`. |
| [vit/](./vit/README.md) | Vision Transformers, whose layers are tokens: `vision_transformer`, `dino`, `clip`, `siglip`, `clip_reid`. |
