# models

## Overview

What is loaded from a checkpoint. The backends inherit from `ImageModel` and `TextModel`.

## Components

| Component | Description |
| --------- | ----------- |
| [image.py](./image.py) | `ImageModel`, the base of every image model: the module PyTorch runs and ONNX exports. |
| [text.py](./text.py) | `TextModel`, the base of every text model, with what prepares its texts. |
