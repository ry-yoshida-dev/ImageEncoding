# siglip

## Overview

SigLIP and SigLIP 2, at one input size or as NaFlex, which keeps the aspect ratio of every image. There is no class token: the global feature is the attention pooling of the patches, which is also the embedding in the joint space.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `SiglipCheckpointLoader`, which loads a checkpoint. |
| [model.py](./model.py) | `SiglipImageModel`, the image side at one input size. |
| [naflex_model.py](./naflex_model.py) | `NaflexImageModel`, the image side of NaFlex, with padded patches. |
| [uniform_attention_pooling.py](./uniform_attention_pooling.py) | `UniformAttentionPooling`, the attention pooling with equal weights. |
| [text_model.py](./text_model.py) | `SiglipTextModel`, the text side. |
| [weights.py](./weights.py) | `SIGLIP_WEIGHTS`, the pinned checkpoints. |
