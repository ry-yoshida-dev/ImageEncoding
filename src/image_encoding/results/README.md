# results

## Overview

What encoding images returns. A CNN and a Vision Transformer hold different arrays, so each has its own types in `layers/`; `global_feature` and `local_feature` mean the same on all of them.

## Components

| Component | Description |
| --------- | ----------- |
| [image.py](./image.py) | `ImageFeatures`, what an encoder returns: the last layer and the requested ones, as NumPy arrays or tensors on a device. |
| [layers/](./layers/README.md) | `LayerFeatures`, the features of one layer, with a type for what each family holds. |
| [tensor_layout.py](./tensor_layout.py) | `TensorLayout`, the tensors an image model returns for the settings, and the features they are arranged in. |
