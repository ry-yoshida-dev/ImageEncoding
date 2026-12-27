# export

## Overview

Exports the image encoder, and the text encoder of CLIP and SigLIP, and runs the export again. An export is run by naming its directory as `weights`, with `runtime` `onnx` or `triton` and the backend, parameters and features it was made with.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | The export to ONNX, for ONNX Runtime or a Triton server. |
| [loader.py](./loader.py) | `EncoderExportLoader`, builds the encoder of an export directory. |
| [manifest.py](./manifest.py) | `ImageEncoderManifest`, what is recorded of the image encoder. |
| [text_manifest.py](./text_manifest.py) | `TextEncoderManifest`, what is recorded of the text encoder and the joint space. |
| [model_role.py](./model_role.py) | `ModelRole`, the names of the exported models. |
