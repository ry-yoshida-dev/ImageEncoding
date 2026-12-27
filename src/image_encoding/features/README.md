# features

## Overview

Which features are taken from the layers of an image model, and the result holding them. `FeatureExtraction.outputs` lists the outputs once; the extractor computes that list and the result is read from it.

## Components

| Component | Description |
| --------- | ----------- |
| [extraction.py](./extraction.py) | `FeatureExtraction`, the `features` section: layers, pooling, normalization. |
| [global_pooling.py](./global_pooling.py) | `GlobalPooling`, how a layer is summarized into one vector. |
| [extractor.py](./extractor.py) | `FeatureExtractor`, the module from pixels to features that PyTorch runs and ONNX exports. |
| [kind.py](./kind.py) | `FeatureKind`, what an output holds: global feature, local feature or embedding. |
| [output.py](./output.py) | `FeatureOutput`, one output: which kind, of which layer. |
| [result.py](./result.py) | `ImageFeatures`, the result, as NumPy arrays or tensors on a device. |
| [layer_result.py](./layer_result.py) | `LayerFeatures`, the part of the result one intermediate layer gives. |
