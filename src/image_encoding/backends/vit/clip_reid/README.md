# clip_reid

## Overview

CLIP-ReID (Li et al., AAAI 2023): the ViT-B/16 image encoder of CLIP fine-tuned for person re-identification, with the parameter names of the authors' checkpoints. The vector is taken before the BN necks, as the authors evaluate.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `ClipReidCheckpointLoader`, which loads a checkpoint and fixes the preprocessing. |
| [model.py](./model.py) | `ClipReidImageModel`, the network. |
| [transformer_block.py](./transformer_block.py) | `ClipReidTransformerBlock`, its transformer block. |
| [weights.py](./weights.py) | `CLIP_REID_WEIGHTS`, the pinned checkpoint. |
