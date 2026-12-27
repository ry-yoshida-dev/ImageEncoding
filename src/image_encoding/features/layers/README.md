# layers

## Overview

The features of one layer, as the arrays its family of models holds. `global_feature` and `local_feature` mean the same on every type, so code that does not care about the family reads only those.

| Type | Holds | `global_feature` | `local_feature` |
| ---- | ----- | ---------------- | --------------- |
| `CnnFeatures` | `feature_map` (B, C, h, w) | Average of the feature map | Feature map |
| `PooledCnnFeatures` | `feature_map`, `pooled` (B, D) | `pooled` | Feature map |
| `ClassTokenFeatures` | `class_token` (B, D), `patch_tokens` (B, N, D) | Class token | Patch tokens |
| `PooledTokenFeatures` | `patch_tokens`, `pooled` (B, D) | `pooled` | Patch tokens |
| `GlobalOnlyFeatures` | `pooled` (B, D) | `pooled` | Left out by the settings |

`pooled` is a vector the arrays do not hold otherwise: the model's own head, such as the attention pooling of SigLIP, the average of patch tokens in a layer without a class token, or a vector scaled to unit length.

## Components

| Component | Description |
| --------- | ----------- |
| [base.py](./base.py) | `LayerFeatures`, the base: what every type can be asked for. |
| [cnn.py](./cnn.py) | `CnnFeatures`, a feature map. |
| [pooled_cnn.py](./pooled_cnn.py) | `PooledCnnFeatures`, a feature map and a vector pooled by the model. |
| [vision_transformer.py](./vision_transformer.py) | `VisionTransformerFeatures`, the base of the types holding patch tokens. |
| [class_token.py](./class_token.py) | `ClassTokenFeatures`, patch tokens and the class token. |
| [pooled_token.py](./pooled_token.py) | `PooledTokenFeatures`, patch tokens and a vector pooled by the model. |
| [global_only.py](./global_only.py) | `GlobalOnlyFeatures`, the vector alone. |
