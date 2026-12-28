# ImageEncoding

## Overview

`image_encoding` turns images into features with public deep learning models. Every model answers to the same names: a **global feature** and **local features** per image, from the last layer and from any intermediate layer.

CNNs and Vision Transformers hold different arrays, so their results have different types: a CNN layer is a feature map, a Vision Transformer layer a class token and patch tokens. `global_feature` and `local_feature` read either by its meaning:

| `backend` | Models | `global_feature` | `local_feature` |
| --------- | ------ | ---------------- | --------------- |
| `resnet` | ResNet | Average of the feature map | Feature map |
| `convnext` | ConvNeXt, ConvNeXt V2 | Average of the feature map | Feature map |
| `vit` | ViT | Class token | Patch tokens |
| `dino` | DINOv2, DINOv3 | Class token | Patch tokens |
| `clip` | CLIP, OpenCLIP, MetaCLIP, DFN, MetaCLIP 2 | Head: joint space with texts | Patch tokens |
| `siglip` | SigLIP, SigLIP 2, SigLIP 2 NaFlex | Head: attention pooling, joint space with texts | Patch tokens; none for NaFlex |
| `osnet_ain` | OSNet-AIN | Head: person re-identification vector, 512 values | Feature map |
| `clip_reid` | CLIP-ReID ViT-B/16 | Head: person re-identification vector, 1280 values | Patch tokens |

For a model with a head, `features.last.global_feature` is the average or class token before it. `l2_normalized_global_feature` is the global feature scaled to unit length.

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

from image_encoding import ENCODER_PRESETS, EncoderLoader, FeatureSettings

settings = ENCODER_PRESETS.load("dino/v2_base")
settings = replace(settings, features=FeatureSettings(layers=(4, 8)))
features = EncoderLoader.load(settings).encode_images(images)
features.global_feature  # (B, 768), the class token
features.local_feature  # (B, 256, 768), the patch tokens
features.local_feature_map  # (B, 768, 16, 16), on the image grid for every model
features.last  # ClassTokenFeatures, with class_token, patch_tokens and grid_shape
features.layer(8).global_feature  # (B, 768)
```

Texts in the joint space of CLIP or SigLIP:

```python
encoder = EncoderLoader.load(ENCODER_PRESETS.load("siglip/v2_base_patch16_224"))
vectors = encoder.encode_images(images).l2_normalized_global_feature
texts = encoder.text_encoder.encode(["a dog on a beach", "a city at night"], is_l2_normalized=True)
similarities = vectors @ texts.T  # (B, 2), cosine
```

Appearance vectors of persons, from their boxes in one or several frames or from crops, `uint8` tensors of shape (3, H, W) of any size:

```python
encoder = EncoderLoader.load(ENCODER_PRESETS.load("osnet_ain/x1_0_msmt17"))
vectors = encoder.encode_box_tensors(frames, boxes, image_indices).l2_normalized_global_feature  # (M, 512), on the GPU
vectors = encoder.encode_tensors(crops).l2_normalized_global_feature
```

The preprocessing of CLIP, DINOv2, ResNet and ConvNeXt keeps only the center of an image. Boxes are fitted into that center, with margins, so that they are encoded whole; `is_box_shown_whole: false` in the settings turns that off. Images and crops given as such are always preprocessed as the checkpoint does.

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
encoder = EncoderLoader.load(ENCODER_PRESETS.load("clip/openai_vit_b16"), downloader)
```

Export to ONNX, and run the export:

```python
from pathlib import Path

from inference_engine import RuntimeKind, RuntimeSettings
from model_downloader import WeightsSettings

from image_encoding import EncoderExporter

EncoderExporter().export(settings, Path("exports/dinov2"))
exported = replace(
    settings,
    weights=WeightsSettings(name="exports/dinov2"),
    execution=RuntimeSettings(runtime=RuntimeKind.ONNX),
)
encoder = EncoderLoader.load(exported)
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
