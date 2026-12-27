# image_encoding

## Overview

`EncoderSettings` builds an `ImageEncoder`: the backend loads the models of a checkpoint, its image model returns the features the settings ask for, and a runtime of `inference_engine` runs the result. CLIP and SigLIP also get a `TextEncoder`.

## Components

| Component | Description |
| --------- | ----------- |
| [settings.py](./settings.py) | `EncoderSettings`, everything an encoder is built from. |
| [presets.py](./presets.py) | `ENCODER_PRESETS`, the packaged presets by name. |
| [encoder.py](./encoder.py) | `ImageEncoder`, images to features in mini-batches, as NumPy arrays or tensors on the device. |
| [text_encoder.py](./text_encoder.py) | `TextEncoder`, texts to embeddings in the joint space of CLIP and SigLIP. |
| [joint_space.py](./joint_space.py) | `JointSpace`, how image and text embeddings compare: logit scale, bias, scores. |
| [score_activation.py](./score_activation.py) | `ScoreActivation`, whether logits become scores by softmax or sigmoid. |
| [backends/](./backends/README.md) | The model implementations, CNNs and Vision Transformers. |
| [model_interfaces/](./model_interfaces/README.md) | The base classes of image and text models, and what they take and return. |
| [features/](./features/README.md) | Which features the settings ask for, and the result holding them, with a type per family of models. |
| [export/](./export/README.md) | Exports to ONNX, for ONNX Runtime and Triton. |
| [config/](./config/README.md) | YAML presets. |
| [cli/](./cli/README.md) | The `image-encode` command. |
