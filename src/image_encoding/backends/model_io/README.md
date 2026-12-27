# model_io

## Overview

What the models of every backend take and return, so that the layers of CNNs and Vision Transformers are read alike: a global class token and a grid of local features.

## Components

| Component | Description |
| --------- | ----------- |
| [input.py](./input.py) | `ImageModelInput`, the image processor arrays an image model reads. |
| [output.py](./output.py) | `ImageModelOutput`, the layers, head and embedding of one forward pass. |
| [layer_output.py](./layer_output.py) | `LayerOutput`, the class token and grid of one layer. |
| [text_input.py](./text_input.py) | `TextModelInput`, the tokenizer arrays a text model reads. |
