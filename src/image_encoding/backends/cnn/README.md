# cnn

## Overview

The backends whose models are CNNs. A layer is a feature map: every location is a local feature, and global features are pooled from it. The files here are what at least two of these backends share.

## Components

| Component | Description |
| --------- | ----------- |
| [feature_map_model.py](./feature_map_model.py) | `FeatureMapImageModel`, the base of every CNN. |
| [transformers_model.py](./transformers_model.py) | `TransformersFeatureMapModel`, the CNNs Hugging Face `transformers` runs. |
| [layer_output.py](./layer_output.py) | `FeatureMapLayerOutput`, one feature map and its pooling. |
| [resnet/](./resnet/README.md) | ResNet. |
| [convnext/](./convnext/README.md) | ConvNeXt and ConvNeXt V2. |
| [osnet_ain/](./osnet_ain/README.md) | OSNet-AIN, light person re-identification. |
