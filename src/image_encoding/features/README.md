# features

## Overview

Which features the settings ask for, and the types holding them. A CNN and a Vision Transformer hold different arrays, so each has its own types in `layers/`; `global_feature` and `local_feature` mean the same on all of them.

`TensorLayout` lists the tensors once: the image model returns them, and `ImageFeatures` is arranged from them.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](./settings.py) | `FeatureSettings`, the `features` section: layers, local features, normalization. |
| [image.py](./image.py) | `ImageFeatures`, what an encoder returns: the last layer and the requested ones, as NumPy arrays or tensors on a device. |
| [joint_image.py](./joint_image.py) | `JointImageFeatures`, what CLIP and SigLIP return, with the embedding in the joint space. |
| [layers/](./layers/README.md) | `LayerFeatures`, the features of one layer, with a type for what each family holds. |
| [model_family.py](./model_family.py) | `ModelFamily`, CNN or Vision Transformer. |
| [tensor_layout.py](./tensor_layout.py) | `TensorLayout`, the tensors a model returns for the settings, and the types they are arranged in. |
| [model_tensor.py](./model_tensor.py) | `ModelTensor`, one of those tensors: what it holds, of which layer. |
| [tensor_kind.py](./tensor_kind.py) | `TensorKind`, what a tensor holds: feature map, class token, patch tokens. |
