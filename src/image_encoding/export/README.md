# export

## Overview

Exports the image encoder, and the text encoder of CLIP and SigLIP, and runs the export again. An export is run by naming its directory as `weights.name`, with `runtime` `onnx` or `triton` and the backend and features it was made with.

## Components

| Component | Description |
| --------- | ----------- |
| [onnx/](./onnx/README.md) | The export to ONNX, for ONNX Runtime or a Triton server. |
| [loader.py](./loader.py) | `EncoderExportLoader`, builds the encoder of an export directory. |
| [image_encoder.py](./image_encoder.py) | `ExportedImageEncoder`, what is recorded of the image encoder. |
| [text_encoder.py](./text_encoder.py) | `ExportedTextEncoder`, what is recorded of the text encoder and the joint space. |
