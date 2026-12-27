# exports

## Overview

Exports the image graph, and the text graph of CLIP and SigLIP, for ONNX Runtime or a Triton server. An export is run by naming its directory as `weights`, with `runtime` `onnx` or `triton` and the backend, parameters and features it was made with.

SigLIP 2 NaFlex cannot be exported, since its position embeddings are resized image by image.

## Components

| Component | Description |
| --------- | ----------- |
| [exporter.py](./exporter.py) | `EncoderExporter`, writes an export directory. |
| [source.py](./source.py) | `EncoderExportSource`, the graphs, processors and manifests of a checkpoint as `OnnxCheckpointExporter` of InferenceEngine exports them. |
| [loader.py](./loader.py) | `EncoderExportLoader`, builds the encoder of an export directory. |
| [manifest.py](./manifest.py) | `ImageEncoderManifest`, what is recorded of the image graph. |
| [text_manifest.py](./text_manifest.py) | `TextEncoderManifest`, what is recorded of the text graph and the joint space. |
| [graph_role.py](./graph_role.py) | `GraphRole`, the names of the graphs. |

## Examples

```python
from inference_engine import OnnxExportSettings, RuntimeKind

EncoderExporter().export(settings, Path("exports/clip_b16"))  # files for ONNX Runtime
triton = OnnxExportSettings(runtime=RuntimeKind.TRITON, triton_model_name_prefix="clip_b16")
EncoderExporter().export(settings, Path("exports/clip_b16_triton"), triton)  # serve its model_repository/
```
