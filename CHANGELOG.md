# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Changed

- **Breaking:** every backend is one model series, under the family of the series, and `backend`, its parameter dataclass
  and its presets are named after it:

  | 0.1.0 | Now |
  | ----- | --- |
  | `convolutional`, `ConvolutionalParameters` | `resnet`, `ResnetParameters`; `convnext`, `ConvnextParameters` |
  | `vision_transformer`, `VisionTransformerParameters` | `vit`, `VitParameters`; `dino`, `DinoParameters` |
  | `convolutional/resnet_50` | `resnet/depth_50` |
  | `convolutional/convnext_tiny_224` | `convnext/tiny_224` |
  | `vision_transformer/vit_base_patch16_224` | `vit/base_patch16_224` |
  | `vision_transformer/dinov2_base` | `dino/v2_base` |
  | `backends.osnet_ain` | `backends.cnn.osnet_ain` |
  | `backends.clip`, `backends.siglip`, `backends.clip_reid` | the same under `backends.vision_transformer` |
  | `backends.model_io`, `backends.model`, `backends.text_model` | `model_interfaces.image`, `model_interfaces.text` |
  | `pretrained.transformers.TransformersCheckpoint` | `ModelDownloader.locate` and `model_loader.transformers.TransformersLoader` |
  | `pretrained.transformers.TransformersFile`, `TransformersPublisher` | the same in `model_downloader` |
  | `pretrained.reid.ReidCheckpoint` | `ModelDownloader.resolve` and `model_loader.StateDictLoader` |
  | `pretrained.reid.MSMT17_TERMS` | `backends.msmt17_terms.MSMT17_TERMS` |

  ONNX and Triton exports of `convolutional` and `vision_transformer` must be made again.
- **Breaking:** `exports` is `export`, with everything specific to ONNX in `export/onnx/`, and `exports.graph_role.GraphRole` is
  `export.ModelRole`. `EncoderExporter` is still imported from `image_encoding`; its export steps are now those of
  InferenceEngine. The `graph` argument of `ImageEncoder` and `TextEncoder` is `model`. Existing exports load unchanged.
- **Breaking:** `LayerOutput` is the base of `FeatureMapLayerOutput` for CNNs and `TokenLayerOutput` for Vision
  Transformers, which pool their own layers, and only `TokenModelOutput` holds an embedding.

## [0.1.0] - 2026-12-27

### Added

- `ImageEncoder`, which turns images into global and local features from any layer of CNN, Vision Transformer, DINOv2,
  DINOv3, CLIP, SigLIP and person re-identification models, and `TextEncoder`, which embeds texts into the joint space
  of CLIP and SigLIP.
- `EncoderSettings` with one parameter dataclass per backend, and `ENCODER_PRESETS`, ready for Hydra.
- `EncoderExporter`, which exports the encoders for ONNX Runtime or a Triton server.
- The `image-encode` command.
