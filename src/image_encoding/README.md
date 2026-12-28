# image_encoding

## Overview

`EncoderLoader` turns `EncoderSettings` into an `ImageEncoder`: the backend loads the models of a checkpoint, its image model returns the features the settings ask for, and a runtime of `inference_engine` runs the result. CLIP and SigLIP also get a `TextEncoder`.

## Components

| Component | Description |
| --------- | ----------- |
| [encoder_loader.py](./encoder_loader.py) | `EncoderLoader`, settings to a loaded encoder, from a checkpoint or an export. |
| [image_encoder.py](./image_encoder.py) | `ImageEncoder`, images to features in mini-batches, as NumPy arrays or tensors on the device. |
| [text_encoder.py](./text_encoder.py) | `TextEncoder`, texts to embeddings in the joint space of CLIP and SigLIP. |
| [settings/](./settings/README.md) | `EncoderSettings`, everything an encoder is built from. |
| [presets.py](./presets.py) | `ENCODER_PRESETS`, the packaged presets by name. |
| [results/](./results/README.md) | What encoding images returns: `ImageFeatures`, and the features of one layer per family of models. |
| [backends/](./backends/README.md) | The models: CNNs and Vision Transformers. |
| [preprocessing/](./preprocessing/README.md) | What is done to images before the image processor of a checkpoint, or in place of its steps. |
| [loading/](./loading/README.md) | Loading the weights of a model, as far as it is the same for every backend, and the base classes of the models. |
| [export/](./export/README.md) | Exports to ONNX, for ONNX Runtime and Triton. |
| [config/](./config/README.md) | YAML presets. |
| [cli/](./cli/README.md) | The `image-encode` command. |
