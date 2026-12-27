# config

## Overview

YAML presets, each naming pinned weights with the settings they run with, loaded with `ENCODER_PRESETS.load("clip/openai_vit_b16")`, `image-encode --preset clip/openai_vit_b16`, or `config@_global_: clip/openai_vit_b16` in the defaults list of a Hydra config whose `hydra.searchpath` holds `pkg://image_encoding`. The folders mirror `backend`. Every field of `EncoderSettings` is written out, so a Hydra override of any needs no `+`.

To run other weights, replace `weights` and state their license in `weights_license`.

## Components

| Component | Weights |
| --------- | ------- |
| [resnet/](./resnet) | `resnet-{18,50,101}` |
| [convnext/](./convnext) | `convnext-{tiny,base}-224`, `convnextv2-base-22k-224` |
| [vit/](./vit) | `vit-base-patch16-224`, `vit-{base,large}-patch16-224-in21k` |
| [dino/](./dino) | `dinov2-{small,base,large,giant}`, `dinov2-with-registers-{small,base,large,giant}` |
| [clip/](./clip) | `clip-vit-base-patch{16,32}`, `clip-vit-large-patch14`, `clip-vit-large-patch14-336` |
| [siglip/](./siglip) | `siglip-base-patch16-224`, `siglip-so400m-patch14-384`, `siglip2-base-patch16-224`, `siglip2-so400m-patch14-384` |
| [osnet_ain/](./osnet_ain) | `osnet-ain-x1.0-msmt17` |
| [clip_reid/](./clip_reid) | `clip-reid-vit-b16-msmt17` |

## Examples

```yaml
encoder:
  backend: clip
  parameters:
    revision: null
    is_pickle_allowed: false
    is_layer_normalized: true
    embedding_pooling: class_token
  weights: clip-vit-base-patch16
  weights_license: null
  features:
    layers: []
    global_pooling: head
    layer_global_pooling: class_token
    is_local_included: true
    is_l2_normalized: false
    generalized_mean_power: 3.0
  batch_size: 16
  is_resized_on_cpu: false
  device: auto
  precision: float32
  runtime: pytorch
  onnx_runtime:
    accelerator: auto
    tensorrt:
      is_fp16_enabled: false
      is_bf16_enabled: false
      engine_cache_directory: null
      timing_cache_directory: null
      max_workspace_bytes: null
      builder_optimization_level: 3
    cuda:
      memory_limit_bytes: null
      arena_extend_strategy: next_power_of_two
      convolution_algorithm_search: exhaustive
      is_tf32_enabled: true
    coreml:
      compute_units: all
      model_format: ml_program
      specialization_strategy: default
      is_low_precision_gpu_accumulation_allowed: false
      model_cache_directory: null
  triton_url: localhost:8000
  triton_protocol: http
```
