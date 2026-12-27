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
  InferenceEngine. The `graph` argument of `ImageEncoder` and `TextEncoder` is `model`.
- **Breaking:** a CNN and a Vision Transformer return different types, which hold what each model yields. `ImageFeatures.last`
  is `CnnFeatures` with `feature_map`, or `ClassTokenFeatures` with `class_token` and `patch_tokens`; models that pool in their
  own way, such as SigLIP, ConvNeXt and the person re-identification models, hold that vector too (`PooledTokenFeatures`,
  `PooledCnnFeatures`). `global_feature` and `local_feature` read all of them by their meaning:
  - `local_feature` of a Vision Transformer is its patch tokens, shape (B, N, D). `local_feature_map` is the former
    channel-first grid, shape (B, D, h, w), for every model.
  - `local_feature` and `embedding` are never None: they raise a `ValueError` where the settings leave local features out or
    the model has no joint space.
  - `ImageFeatures.layers` maps layer numbers to features, and `LayerFeatures` no longer has `layer`.
  - `image-encode` writes `local_feature_map` instead of `local_feature`, in the same shape.
- **Breaking:** `FeatureExtractor` is part of `ImageModel`, which goes from pixels to the features it is loaded for, and is what
  PyTorch runs and ONNX exports. `EncoderParameters.load` takes the `features` of the settings. `TensorLayout.tensors`
  replaces `FeatureExtraction.outputs`.
- **Breaking:** `FeatureExtraction` is `FeatureSettings`, with `layers`, `is_local_included` and `is_l2_normalized`. How a layer is
  pooled now follows from the model, so `GlobalPooling`, `global_pooling`, `layer_global_pooling` and `generalized_mean_power`
  are gone, from the `features` section too: the average of a CNN feature map, the class token of a Vision Transformer, the
  average of patch tokens in the intermediate layers of SigLIP, and the head of the model, if it has its own, for the last
  layer. Pool `local_feature` for anything else.
- **Breaking:** `FeatureOutput` is `ModelTensor`, `FeatureKind` is `TensorKind`, and `to_outputs` and `from_outputs` are
  `to_model_tensors` and `from_model_tensors`.
- **Breaking:** exported image encoders record these settings and return these arrays, so every export must be made again.

## [0.1.0] - 2026-12-27

### Added

- `ImageEncoder`, which turns images into global and local features from any layer of CNN, Vision Transformer, DINOv2,
  DINOv3, CLIP, SigLIP and person re-identification models, and `TextEncoder`, which embeds texts into the joint space
  of CLIP and SigLIP.
- `EncoderSettings` with one parameter dataclass per backend, and `ENCODER_PRESETS`, ready for Hydra.
- `EncoderExporter`, which exports the encoders for ONNX Runtime or a Triton server.
- The `image-encode` command.
