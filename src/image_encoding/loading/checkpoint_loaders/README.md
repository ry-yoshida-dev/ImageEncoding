# checkpoint_loaders

## Overview

A `CheckpointLoader` per file format, which the backends inherit from.

## Components

| Component | Description |
| --------- | ----------- |
| [transformers.py](./transformers.py) | `TransformersCheckpointLoader`, for checkpoints Hugging Face `transformers` reads. |
| [state_dict.py](./state_dict.py) | `StateDictCheckpointLoader`, for `.pth` files. |
