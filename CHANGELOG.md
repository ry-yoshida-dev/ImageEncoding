# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Changed

- **Breaking:** `EncoderExporter.export` takes the `OnnxExportSettings` of
  [InferenceEngine](https://github.com/ry-yoshida-dev/InferenceEngine) 0.3.0, the new name of `GraphExportSettings`.
  Exports made before still load.
- **Breaking:** an `ImageEncoder` or `TextEncoder` built by hand takes a `ModelRuntime`, the new name of `GraphRuntime`.
- Checkpoints are read by [ModelLoader](https://github.com/ry-yoshida-dev/ModelLoader), and located and declared by
  [ModelDownloader](https://github.com/ry-yoshida-dev/ModelDownloader) 0.4.0, instead of by code of this package.

### Removed

- **Breaking:** `TransformersPublisher` and `TransformersFile` of `image_encoding.pretrained.transformers`; import them
  from `model_downloader`.
- **Breaking:** `image_encoding.pretrained.reid.legacy_unpickler`; `model_loader.StateDictLoader` reads such files.

### Fixed

- Person re-identification checkpoints that are not pinned and were saved in the format before PyTorch 1.6 are refused
  with every PyTorch version, not only since 2.16. With PyTorch before 2.16, this needs a ModelLoader newer than 0.1.0.

## [0.1.0] - 2026-12-27

### Added

- `ImageEncoder`, which turns images into global and local features from any layer of CNN, Vision Transformer, DINOv2,
  DINOv3, CLIP, SigLIP and person re-identification models, and `TextEncoder`, which embeds texts into the joint space
  of CLIP and SigLIP.
- `EncoderSettings` with one parameter dataclass per backend, and `ENCODER_PRESETS`, ready for Hydra.
- `EncoderExporter`, which exports the encoders for ONNX Runtime or a Triton server.
- The `image-encode` command.
