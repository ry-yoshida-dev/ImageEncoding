# tests

## Overview

Tests on tiny models with random weights, so nothing is downloaded. Those marked `pretrained` download real weights and run with `--run-pretrained`.

## Components

| Component | Description |
| --------- | ----------- |
| [conftest.py](./conftest.py) | The `--run-pretrained` option. |
| [tiny_architecture.py](./tiny_architecture.py) | `TinyArchitecture`, the architectures tiny models are built of. |
| [tiny_checkpoints.py](./tiny_checkpoints.py) | Tiny checkpoints and their settings. |
| [assertions.py](./assertions.py) | Comparison of arrays and tensors. |
| [sample_images.py](./sample_images.py) | Images of random pixels. |
| [reid_reference.py](./reid_reference.py) | The re-identification networks of [reference/](./reference/README.md) with random weights. |
| [reference/](./reference/README.md) | The authors' code of the re-identification networks. |
| [test_image_models.py](./test_image_models.py) | Every architecture against its model of `transformers`: layers, tokens, embeddings, global features. |
| [test_reid.py](./test_reid.py) | The re-identification networks and their preprocessing against the authors' code, and reading `.pth` files. |
| [test_layer_features.py](./test_layer_features.py) | Global feature of a layer, as a feature map and as tokens, with padding and in half precision. |
| [test_features.py](./test_features.py) | Which arrays each family holds, their meaning, and results. |
| [test_encoder.py](./test_encoder.py) | Batching, tensors, texts and loading of checkpoints. |
| [test_center_crop_fitter.py](./test_center_crop_fitter.py) | Whole images in the center crops of image processors. |
| [test_short_side_resize.py](./test_short_side_resize.py) | Which images are too elongated for which image processors. |
| [test_settings.py](./test_settings.py) | Settings, presets, Hydra, and refusal of a use the licensing does not allow. |
| [test_onnx_export.py](./test_onnx_export.py) | ONNX Runtime and Triton against PyTorch. |
| [test_cli.py](./test_cli.py) | The `image-encode` command. |
| [test_pretrained.py](./test_pretrained.py) | Real weights. |
