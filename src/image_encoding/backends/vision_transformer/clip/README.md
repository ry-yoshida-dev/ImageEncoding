# clip

## Overview

CLIP and the models built like it: OpenCLIP, MetaCLIP and DFN weights converted to `transformers`, and MetaCLIP 2. The class token is global and is projected into the joint space with the texts.

## Components

| Component | Description |
| --------- | ----------- |
| [parameters.py](./parameters.py) | `ClipParameters`, which loads a checkpoint. |
| [architecture.py](./architecture.py) | `ClipArchitecture`, the models a checkpoint may hold. |
| [model.py](./model.py) | `ClipImageModel`, the image side with its projection. |
| [embedding_pooling.py](./embedding_pooling.py) | `ClipEmbeddingPooling`, the tokens the embedding is projected from. |
| [text_model.py](./text_model.py) | `ClipTextModel`, the text side with its projection. |
| [weights.py](./weights.py) | `CLIP_WEIGHTS`, the pinned checkpoints. |
