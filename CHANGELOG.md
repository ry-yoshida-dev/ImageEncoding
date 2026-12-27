# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Fixed

- Person re-identification checkpoints that are not pinned and were saved in the format before PyTorch 1.6 are refused
  with every PyTorch version, not only since 2.16.

## [0.1.0] - 2026-12-27

### Added

- `ImageEncoder`, which turns images into global and local features from any layer of CNN, Vision Transformer, DINOv2,
  DINOv3, CLIP, SigLIP and person re-identification models, and `TextEncoder`, which embeds texts into the joint space
  of CLIP and SigLIP.
- `EncoderSettings` with one parameter dataclass per backend, and `ENCODER_PRESETS`, ready for Hydra.
- `EncoderExporter`, which exports the encoders for ONNX Runtime or a Triton server.
- The `image-encode` command.
