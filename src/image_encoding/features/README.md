# features

## Overview

Which features the settings ask for, and the result holding them. A CNN and a Vision Transformer hold different arrays, so each has its own types in `layers/`; `global_feature` and `local_feature` mean the same on all of them.

`FeatureLayout` lists the outputs once: the image model computes that list, and the result is read from it.

## Components

| Component | Description |
| --------- | ----------- |
| [extraction.py](./extraction.py) | `FeatureExtraction`, the `features` section: layers, pooling, normalization. |
| [global_pooling.py](./global_pooling.py) | `GlobalPooling`, how a layer is summarized into one vector. |
| [family.py](./family.py) | `ModelFamily`, CNN or Vision Transformer. |
| [layers/](./layers/README.md) | `LayerFeatures`, the features of one layer, with a type for what each family holds. |
| [result.py](./result.py) | `ImageFeatures`, the result: the last layer and the requested ones, as NumPy arrays or tensors on a device. |
| [joint_result.py](./joint_result.py) | `JointImageFeatures`, the result of CLIP and SigLIP, with the embedding in the joint space. |
| [layout.py](./layout.py) | `FeatureLayout`, the outputs and result types that follow from the settings and the family. |
| [kind.py](./kind.py) | `FeatureKind`, what an output holds. |
| [output.py](./output.py) | `FeatureOutput`, one output: which kind, of which layer. |
