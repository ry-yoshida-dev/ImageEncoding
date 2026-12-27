# clip

## Overview

CLIP and the models built like it: OpenCLIP, MetaCLIP and DFN weights converted to `transformers`, and MetaCLIP 2. The class token is global and is projected into the joint space with the texts.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `ClipCheckpointLoader`, which loads a checkpoint. |
| [model.py](./model.py) | `ClipImageModel`, the image side with its projection. |
| [text_model.py](./text_model.py) | `ClipTextModel`, the text side with its projection. |
| [weights.py](./weights.py) | `CLIP_WEIGHTS`, the pinned checkpoints. |
