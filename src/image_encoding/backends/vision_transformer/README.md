# vision_transformer

## Overview

The backends whose models are Vision Transformers. A layer is a sequence of tokens: patch tokens are local, and the class token, where there is one, is global. The files here are what at least two of these backends share.

## Components

| Component | Description |
| --------- | ----------- |
| [token_model.py](./token_model.py) | `TokenImageModel`, the base of every Vision Transformer, which splits its tokens. |
| [transformers_model.py](./transformers_model.py) | `TransformersImageModel`, the Vision Transformers Hugging Face `transformers` runs. |
| [layer_output.py](./layer_output.py) | `TokenLayerOutput`, the class token and patch tokens of one layer, and their pooling. |
| [output.py](./output.py) | `TokenModelOutput`, the output of a forward pass, with the embedding in the joint space. |
| [vit/](./vit/README.md) | ViT. |
| [dino/](./dino/README.md) | DINOv2 and DINOv3. |
| [clip/](./clip/README.md) | CLIP and MetaCLIP 2. |
| [siglip/](./siglip/README.md) | SigLIP and SigLIP 2. |
| [clip_reid/](./clip_reid/README.md) | CLIP-ReID, accurate person re-identification. |
