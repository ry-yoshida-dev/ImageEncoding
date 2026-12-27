# onnx

## Overview

The export of a checkpoint of any backend to ONNX. `OnnxCheckpointExporter` of InferenceEngine does the export; this folder says what an encoder consists of. SigLIP 2 NaFlex cannot be exported, since its position embeddings are resized image by image.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `EncoderExporter`, exports the checkpoint of `EncoderSettings` into a directory. |
| [source.py](./source.py) | `EncoderOnnxSource`, the models of a loaded checkpoint and what is saved with them. |

## Examples

```python
from inference_engine import OnnxExportSettings, RuntimeKind

EncoderExporter().export(settings, Path("exports/clip_b16"))  # files for ONNX Runtime
triton = OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="clip_b16")
EncoderExporter().export(settings, Path("exports/clip_b16_triton"), triton)  # serve its model_repository/
```
