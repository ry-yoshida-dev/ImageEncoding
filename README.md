# ImageEncoding

## Overview

`image_encoding` turns images into features with public deep learning models. Every model answers to the same names: a **global feature** and **local features** per image, from the last layer and from any intermediate layer, and, for CLIP and SigLIP, an **embedding** in the joint space that texts are embedded into too.

CNNs and Vision Transformers hold different arrays, so their results have different types: a CNN layer is a feature map, a Vision Transformer layer a class token and patch tokens. `global_feature` and `local_feature` read either by its meaning:

| `backend` | Models | Global feature of the last layer (`head`) | Local features | Text |
| --------- | ------ | ----------------------------------------- | -------------- | ---- |
| `resnet` | ResNet | Average of the last feature map, as the model pools it | Feature map | |
| `convnext` | ConvNeXt, ConvNeXt V2 | Average of the last feature map, as the model pools it | Feature map | |
| `vit` | ViT | Class token | Patch tokens | |
| `dino` | DINOv2, DINOv3 | Class token | Patch tokens | |
| `clip` | CLIP, OpenCLIP, MetaCLIP, DFN, MetaCLIP 2 | Class token | Patch tokens | Joint space, softmax |
| `siglip` | SigLIP, SigLIP 2, SigLIP 2 NaFlex | Attention pooling | Patch tokens; none for NaFlex | Joint space, sigmoid |
| `osnet_ain` | OSNet-AIN | Person re-identification vector, 512 values | Feature map | |
| `clip_reid` | CLIP-ReID ViT-B/16 | Person re-identification vector, 1280 values | Patch tokens | |

An encoder is described by one `EncoderSettings` dataclass, read from a packaged YAML preset, a file in the same format, or a Hydra configuration. It runs on PyTorch, ONNX Runtime or Triton through [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine). Preset weights are pinned, verified and licensed, so a `UsePolicy` refuses an intended use before anything is downloaded.

The person re-identification weights are trained on MSMT17, whose agreement allows academic use only and says nothing about trained models. Their commercial use is therefore declared unspecified, which a `UsePolicy` refuses unless told to accept unspecified uses.

Details are in [src/image_encoding/](./src/image_encoding/README.md).

## Installation

```bash
uv add image-encoding --index https://ry-yoshida-dev.github.io/python-index/simple/
# ONNX export and ONNX Runtime: image-encoding[onnx]; Triton client: image-encoding[triton]
```

## Usage

```python
from dataclasses import replace

from image_encoding import ENCODER_PRESETS, FeatureExtraction, GlobalPooling

settings = ENCODER_PRESETS.load("dino/v2_base")
settings = replace(settings, features=FeatureExtraction(layers=(4, 8), layer_global_pooling=GlobalPooling.CLASS_TOKEN))
features = settings.build().encode_images(images)
features.global_feature  # (B, 768), the class token
features.local_feature  # (B, 256, 768), the patch tokens
features.local_feature_map  # (B, 768, 16, 16), on the image grid for every model
features.last  # ClassTokenFeatures, with class_token, patch_tokens and grid_shape
features.layer(8).global_feature  # (B, 768)
```

Texts in the joint space of CLIP or SigLIP:

```python
encoder = ENCODER_PRESETS.load("siglip/v2_base_patch16_224").build()
embeddings = encoder.encode_images(images).embedding
texts = encoder.text_encoder.encode(["a dog on a beach", "a city at night"])
scores = encoder.text_encoder.joint_space.scores(embeddings, texts)  # (B, 2)
```

Appearance vectors of person crops, already on the GPU as `uint8` tensors of shape (3, H, W) of any size, from one or several frames:

```python
encoder = ENCODER_PRESETS.load("osnet_ain/x1_0_msmt17").build()
vectors = encoder.encode_tensors(crops).global_feature  # (M, 512), unit length, on the GPU
```

Refuse weights a commercial product may not use, before they are downloaded:

```python
from license_kit import IntendedUse, UsePolicy
from model_downloader import ModelDownloader

use = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=True,
    is_redistributed=False,
    is_offered_over_network=True,
)
downloader = ModelDownloader(use_policy=UsePolicy(intended_use=use))
encoder = ENCODER_PRESETS.load("clip/openai_vit_b16").build(downloader)
```

Export to ONNX, and run the export:

```python
from pathlib import Path

from inference_engine import RuntimeKind

from image_encoding import EncoderExporter

EncoderExporter().export(settings, Path("exports/dinov2"))
encoder = replace(settings, weights="exports/dinov2", runtime=RuntimeKind.ONNX).build()
```

From the command line, one `.npz` per image and `texts.npz`:

```bash
image-encode --preset clip/openai_vit_b16 --layers 6 --texts "a dog" "a cat" --output-directory features images/
```

## Development

```bash
uv sync --all-extras
uv run pytest  # --run-pretrained also checks real weights
```
