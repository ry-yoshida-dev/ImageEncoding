# backends

## Overview

The implementations `EncoderSettings` chooses from with `backend`: one folder each, holding everything only that backend uses. Models that run through the same code and differ only by checkpoint share one backend. The files here are what at least two backends share.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `EncoderBackend`, the names of the backends, each with its parameter dataclass. |
| [parameters.py](./parameters.py) | `EncoderParameters`, the base of every backend's parameters, which loads its models. |
| [loaded_models.py](./loaded_models.py) | `LoadedModels`, what a backend loads: image model, image processor, text model. |
| [model.py](./model.py) | `ImageModel`, the base of every image model. |
| [token_model.py](./token_model.py) | `TokenImageModel`, how every Vision Transformer splits its tokens into global and local. |
| [transformers_model.py](./transformers_model.py) | `TransformersImageModel`, the Vision Transformers Hugging Face `transformers` runs. |
| [text_model.py](./text_model.py) | `TextModel`, the base of the text models of CLIP and SigLIP. |
| [model_io/](./model_io/README.md) | What image and text models take and return. |
| [transformers_parameters.py](./transformers_parameters.py) | `TransformersParameters`, the parameters of every backend whose checkpoints Hugging Face `transformers` loads. |
| [convolutional/](./convolutional/README.md) | ResNet, ConvNeXt, ConvNeXt V2. |
| [vision_transformer/](./vision_transformer/README.md) | ViT, DINOv2, DINOv3. |
| [clip/](./clip/README.md) | CLIP and MetaCLIP 2. |
| [siglip/](./siglip/README.md) | SigLIP and SigLIP 2. |
| [osnet_ain/](./osnet_ain/README.md) | OSNet-AIN, light person re-identification. |
| [clip_reid/](./clip_reid/README.md) | CLIP-ReID, accurate person re-identification. |
