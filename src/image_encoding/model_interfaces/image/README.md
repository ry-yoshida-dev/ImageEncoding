# image

## Overview

What every image model takes and returns. Each family of models adds its own form of a layer.

## Components

| Component | Description |
| --------- | ----------- |
| [model.py](./model.py) | `ImageModel`, the base of every image model. |
| [input.py](./input.py) | `ImageModelInput`, the image processor arrays an image model reads. |
| [output.py](./output.py) | `ImageModelOutput`, the layers and head of one forward pass. |
| [layer_output.py](./layer_output.py) | `LayerOutput`, the base of a layer, with its local features and their pooling. |
