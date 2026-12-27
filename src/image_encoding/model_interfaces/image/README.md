# image

## Overview

What every image model takes and returns. `ImageModel` is the module PyTorch runs and ONNX exports: a backend implements its network, and the choice of layers, pooling and normalization is shared. Each family of models adds its own form of a layer.

## Components

| Component | Description |
| --------- | ----------- |
| [model.py](./model.py) | `ImageModel`, the base of every image model, from pixels to features. |
| [input.py](./input.py) | `ImageModelInput`, the image processor arrays an image model reads. |
| [output.py](./output.py) | `ImageModelOutput`, the layers and heads the network yields. |
| [layer_output.py](./layer_output.py) | `LayerOutput`, the base of a layer, with its arrays and their pooling. |
