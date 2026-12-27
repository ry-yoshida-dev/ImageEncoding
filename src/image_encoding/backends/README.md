# backends

## Overview

The implementations `EncoderSettings` chooses from with `backend`: one folder per model series, under the family of the series. The files here are what both families share or what joins them.

## Components

| Component | Description |
| --------- | ----------- |
| [cnn/](./cnn/README.md) | CNNs, whose layers are feature maps: `resnet`, `convnext`, `osnet_ain`. |
| [vision_transformer/](./vision_transformer/README.md) | Vision Transformers, whose layers are tokens: `vit`, `dino`, `clip`, `siglip`, `clip_reid`. |
| [backend.py](./backend.py) | `EncoderBackend`, the names of the backends, each with its parameter dataclass. |
| [parameters.py](./parameters.py) | `EncoderParameters`, the base of every backend's parameters, which loads its models. |
| [transformers_parameters.py](./transformers_parameters.py) | `TransformersParameters`, the parameters of every backend whose checkpoints Hugging Face `transformers` loads. |
| [state_dict_parameters.py](./state_dict_parameters.py) | `StateDictParameters`, the parameters of every backend whose checkpoints are `.pth` files. |
| [loaded_models.py](./loaded_models.py) | `LoadedModels`, what a backend loads: image model, image processor, text model. |
| [msmt17_terms.py](./msmt17_terms.py) | `MSMT17_TERMS`, the terms of the dataset the person re-identification weights of both families are trained on. |
