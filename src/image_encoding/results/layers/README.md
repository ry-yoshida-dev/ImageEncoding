# layers

## Overview

The features of one layer, as the arrays its family of models holds. `global_feature` and `local_feature` mean the same on every type, so code that does not care about the family reads only those.

| Type | Holds | `global_feature` | `local_feature` |
| ---- | ----- | ---------------- | --------------- |
| `CnnFeatures` | `feature_map` (B, C, h, w) | Average of the feature map | Feature map |
| `ClassTokenFeatures` | `class_token` (B, D), `patch_tokens` (B, N, D) | Class token | Patch tokens |
| `PatchTokenFeatures` | `patch_tokens` (B, N, D) | Average of the patch tokens | Patch tokens |
| `GlobalOnlyFeatures` | `pooled` (B, D) | One of the above, pooled in the model | Left out by the settings |

`l2_normalized_global_feature` is the global feature scaled to unit length.

## Components

| Component | Description |
| --------- | ----------- |
| [base.py](./base.py) | `LayerFeatures`, the base: what every type can be asked for. |
| [cnn.py](./cnn.py) | `CnnFeatures`, a layer of a CNN. |
| [patch_token.py](./patch_token.py) | `PatchTokenFeatures`, a layer of a Vision Transformer without a class token. |
| [class_token.py](./class_token.py) | `ClassTokenFeatures`, a layer of a Vision Transformer with one. |
| [global_only.py](./global_only.py) | `GlobalOnlyFeatures`, a layer whose local features are left out. |
