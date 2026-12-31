# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

## [0.7.0] - 2026-12-31

### Changed

- ModelDownloader 0.8.0 is needed, whose declaration of weights is not compatible with earlier versions.

## [0.6.1] - 2026-12-29

### Fixed

- `encode_images` and `encode_tensors` read each image of a sequence that loads them on access once. 0.6.0 read them four
  times and twice.

## [0.6.0] - 2026-12-29

### Changed

- Needs DictConfigHandler 0.3.1, ImageContainer 0.5.1, InferenceEngine 0.8.0, ModelDownloader 0.6.0 and ModelLoader 0.2.0.
- The presets list `fixed_batch_size` of the Core ML settings.
- **Breaking:** `CenterCropFitter` replaces `CenterCropPadder` in `image_encoding.preprocessing`: a box is resized straight
  into the center crop of the image processor instead of being padded at its own size first. **Stored features of boxes
  from `encode_boxes` and `encode_box_tensors` have to be computed again** for CLIP, DINOv2, ResNet and ConvNeXt before
  they are compared with new ones: the cosine similarity of old and new was 0.96 to 1 for boxes of hundreds of pixels,
  about 0.95 for some ten and down to 0.7 for a few pixels. Features of whole images and texts, of boxes with
  `is_box_shown_whole: false`, and of all other backends are the same as in 0.5.0 and stay valid.
- **Breaking:** `encode_boxes` and `encode_box_tensors` raise `ValueError` for boxes with coordinates that are not numbers,
  which gave the features of the pixel at the top left. Needs ImageTools 0.3.0.
- **Breaking:** Images so elongated that CLIP, DINOv2, ResNet or ConvNeXt would resize them to more than 179 million pixels,
  with a long side over 2730 times the short one at 256 pixels, raise a `ValueError`: one of 1 x 20000 took 3.8 GB.
  Boxes only have this limit with `is_box_shown_whole: false`, and `image-encode` skips such images.
- **Breaking:** `EncoderLoader` and `EncoderExporter` refuse a `transformers` checkpoint that lacks weights, which
  `transformers` fills with random numbers.
- **Breaking:** `image-encode` refuses images whose names differ only in case, such as `A.jpg` and `a.png`.

### Added

- `ImageEncoder.check_image_size`, which refuses an image too elongated for the image processor.

### Fixed

- `encode_boxes` and `encode_box_tensors` cut off up to an eighth of a small box at the top and left, and placed it off
  center, with DINOv2, ResNet and ConvNeXt, as its margins were rounded to whole pixels of the box.
- A long, thin box no longer takes the memory of a square of its length: one of 5 x 4000 pixels took 63 MB per crop with
  DINOv2, now 0.15 MB.
- `encode_boxes` no longer keeps every image of a mini-batch in memory for its crops, and `encode_box_tensors` no longer
  copies the crops of all boxes at once for BGR images.
- Boxes are also encoded whole with image processors that stretch images to more than they keep of them.
- Vision Transformers only keep the hidden states of the requested layers, with transformers 5.24 or later, and CLIP-ReID
  with any; both kept those of every layer.
- `TextEncoder` raises `TypeError` for a single string, whose characters it embedded one by one.
- Images without pixels raise a `ValueError` that says so, instead of a `RuntimeError` about shapes.
- `encode_images`, `encode_tensors` and `encode_boxes` check every image before the first is encoded. An image they refuse
  was only found when its mini-batch came, after the work on those before it.
- `encode_tensors` raises `TypeError` for a mix of tensors and other images whatever the batch size. It encoded a mix whose
  mini-batches happened to hold one kind each.
- `image-encode` refuses an image named like `Texts.jpg` together with `--texts`, whose `texts.npz` replaced its features on
  file systems that ignore case, as those of macOS and Windows do.
- `EncoderLoader` refuses a device or precision the machine lacks before it downloads and loads the weights, not after.
- An export into the directory of an earlier one removes the record of that first. After an export that failed
  midway, the directory still loaded, with new models beside old ones.
- `image-encode` skips every damaged image file, whatever error Pillow raises for it.
- `image-encode` names the file it cannot read; it printed the number of the error, such as `2`.
- Without local features, Vision Transformers with a class token no longer keep all tokens of every mini-batch in memory
  until the last image is encoded, on the device with `encode_tensors` and on the CPU also with `encode_images`. DINOv2 at
  224 pixels held 257 times what the class tokens take.
- Arrays from `ImageFeatures.to_numpy` and `iter_encode_images` own their memory. On the CPU they shared it with the
  tensors, and a layer requested twice, such as 12 and -1, was one array, so that changing one changed the other.
- `TextEncoder` may be used from several threads with different `is_truncated`. Now and then a call failed, as the calls
  changed the padding and truncation of each other.
- `image-encode` refuses an output directory in which a written file would replace an image, such as through a link. One
  it cannot write to is refused before the encoder is loaded, not after the first mini-batch.
- `image-encode` says in one line why an encoder cannot be loaded, instead of a traceback.

## [0.5.0] - 2026-12-28

Needs ImageTools 0.2.1.

### Added

- `EncoderSettings.is_box_shown_whole`, on by default, and `ImageFeatures.select`, which takes the features of some
  images.

### Fixed

- `encode_boxes` and `encode_box_tensors` encode boxes whole with CLIP, DINOv2, ResNet and ConvNeXt, whose preprocessing
  keeps only the center of an image: of a person three times as tall as wide, a third or less. Features of boxes differ
  from those of 0.4.0 for these models; `is_box_shown_whole: false` gives the former ones.
- `encode_boxes` crops on the host, one image at a time, and only puts the crops of one mini-batch on the device. It
  padded all images to the largest and held them there at once.
- `encode_boxes` and `encode_box_tensors` raise `IndexError` for a negative image index, which encoded the box in the
  images counted from the last.

## [0.4.0] - 2026-12-28

Needs ImageTools 0.2.0.

### Added

- `ImageEncoder.encode_boxes` and `encode_box_tensors`, which encode boxes in images, cropped by ImageTools.

## [0.3.0] - 2026-12-28

Needs InferenceEngine 0.6.0.

### Changed

- **Breaking:** what was called an export manifest is named after what it holds, as in InferenceEngine. The JSON files
  are unchanged, so existing exports load.

  | Before | After |
  | ------ | ----- |
  | `ImageEncoderManifest` | `ExportedImageEncoder` |
  | `TextEncoderManifest` | `ExportedTextEncoder` |
  | `export.manifest` | `export.image_encoder` |
  | `export.text_manifest` | `export.text_encoder` |

## [0.2.0] - 2026-12-28

### Changed

- **Breaking:** `ImageEncoder.license`, the license of the weights, always set, replaces `use_assessment`;
  `license_kit.UseAssessment.of(encoder.license, use)` gives the requirements of a use.
- The OpenCLIP, MetaCLIP, MetaCLIP 2 and DFN checkpoints, and five more of SigLIP, are pinned and declare their license.
- `weights` is the `WeightsSettings` of ModelDownloader, imported from `model_downloader`.
- **Breaking:** `EncoderSettings.build(downloader)` is `EncoderLoader.load(settings, downloader)`, and `EncoderSettings` only holds
  values: `tensor_layout` is gone, and an option the backend would ignore is refused on loading.
- **Breaking:** `ImageEncoder` and `TextEncoder` are dataclasses built by keyword.
- **Breaking:** `is_resized_on_cpu` is removed: images are resized and normalized on the device of the model. On a GPU, features
  differ slightly from those of a CPU, because resized pixels are rounded differently.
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
  | `backends.clip`, `backends.siglip`, `backends.clip_reid` | the same under `backends.vit` |
  | `backends.model_io`, `backends.model` | `loading.ImageModel`, `loading.TextModel` |
  | `encoder` | `image_encoder` |
  | `pretrained.transformers.TransformersCheckpoint` | `ModelDownloader.locate` and `model_loader.transformers.TransformersLoader` |
  | `pretrained.transformers.TransformersFile`, `TransformersPublisher` | the same in `model_downloader` |
  | `pretrained.reid.ReidCheckpoint` | `ModelDownloader.resolve` and `model_loader.StateDictLoader` |
  | `pretrained.reid.MSMT17_TERMS` | `license_kit.DatasetTerms.MSMT17` |

  ONNX and Triton exports of `convolutional` and `vision_transformer` must be made again.
- **Breaking:** `exports` is `export`, with everything specific to ONNX in `export/onnx/`, and `exports.graph_role.GraphRole` is
  gone; each manifest has the `MODEL_NAME` of its model. `EncoderExporter` is still imported from `image_encoding`; its export steps are now those of
  InferenceEngine. The `graph` argument of `ImageEncoder` and `TextEncoder` is `model`.
- **Breaking:** a CNN and a Vision Transformer return different types, which hold what each model yields. `ImageFeatures.last`
  is `CnnFeatures` with `feature_map`, `ClassTokenFeatures` with `class_token` and `patch_tokens`, or `PatchTokenFeatures` for
  SigLIP, which has no class token. `global_feature` and `local_feature` read all of them by their meaning:
  - `local_feature` of a Vision Transformer is its patch tokens, shape (B, N, D). `local_feature_map` is the former
    channel-first grid, shape (B, D, h, w), for every model.
  - `local_feature` is never None: it raises a `ValueError` where the settings leave local features out.
  - `ImageFeatures.layers` maps layer numbers to features, and `LayerFeatures` no longer has `layer`.
  - `image-encode` writes `local_feature_map` instead of `local_feature`, in the same shape. The former
    `joint_embedding` is `global_feature`.
- **Breaking:** `FeatureExtractor` is part of `ImageModel`, which goes from pixels to the features it is loaded for, and is what
  PyTorch runs and ONNX exports. `EncoderParameters.load` takes the `features` of the settings. `TensorLayout.tensor_names`
  replaces `FeatureExtraction.outputs`.
- **Breaking:** `global_feature` is the output of the head for every model with one: CLIP, SigLIP, OSNet and CLIP-ReID. For
  CLIP it was the class token, which is now `last.global_feature`, as is the vector before the head of the others. The
  `global_feature` of ConvNeXt is the plain average of its feature map, without the layer norm of the model.
- **Breaking:** `JointSpace` and `ScoreActivation` are gone: scoring images against texts is the work of
  OpenVocabularyClassification. `TextEncoder` has the trained `logit_scale` and `logit_bias` it needs.
- **Breaking:** the settings of an encoder are four sections: `backend`, `weights`, `features` and `execution`.
  `EncoderSettings.parameters`, `backend_parameters`, `weights_license` and the parameter dataclasses of the backends are gone:

  | 0.1.0 | Now |
  | ----- | --- |
  | `weights` | `weights.name` |
  | `weights_license` | `weights.license` |
  | `parameters.revision`, `parameters.is_pickle_allowed` | `weights.revision`, `weights.is_pickle_allowed` |
  | `parameters.is_layer_normalized`, `parameters.embedding_pooling: patch_mean` | `features.is_layer_normalized`, `features.is_patch_mean_embedded: true` |
  | `ClipEmbeddingPooling`, `SiglipEmbeddingPooling` | gone; `is_patch_mean_embedded` |

  An option the backend would have to ignore is a `ValueError`.
- **Breaking:** how an encoder runs is in a section of its own, `execution`, which is the `RuntimeSettings` of
  InferenceEngine and the same for every model: `device`, `precision`, `batch_size`, `runtime`, `onnx_runtime`,
  `triton_url` and `triton_protocol` move there. `EncoderSettings(device=...)` is
  `EncoderSettings(execution=RuntimeSettings(device=...))`.
- **Breaking:** `FeatureExtraction` is `FeatureSettings`, with `layers` and `is_local_included`. The pooling of a layer follows
  from the model, so `GlobalPooling`, `global_pooling`, `layer_global_pooling` and `generalized_mean_power` are gone, from the
  `features` section too. So is `is_l2_normalized`: read `l2_normalized_global_feature` instead,
  or pass `--l2-normalized` to `image-encode`. The person re-identification presets no longer return vectors of unit length.
- **Breaking:** `FeatureOutput` and `FeatureKind` are gone: model outputs go by their names, such as
  `layer_3_patch_tokens`. `to_outputs` and `from_outputs` are `to_model_tensors` and `from_model_tensors`.
- **Breaking:** exported image encoders record these settings and return these arrays, so every export must be made again.
- **Breaking:** the `runtime` of `TextEncoder.from_model` is `placement`, a `TorchDevicePlacement`, as `inference-engine` now
  names its `TorchRuntime`.

  | Before | Now |
  | ------ | --- |
  | `TextEncoder.from_model(model, runtime=TorchRuntime(...))` | `TextEncoder.from_model(model, placement=TorchDevicePlacement(...))` |

## [0.1.0] - 2026-12-27

### Added

- `ImageEncoder`, which turns images into global and local features from any layer of CNN, Vision Transformer, DINOv2,
  DINOv3, CLIP, SigLIP and person re-identification models, and `TextEncoder`, which embeds texts into the joint space
  of CLIP and SigLIP.
- `EncoderSettings` with one parameter dataclass per backend, and `ENCODER_PRESETS`, ready for Hydra.
- `EncoderExporter`, which exports the encoders for ONNX Runtime or a Triton server.
- The `image-encode` command.
