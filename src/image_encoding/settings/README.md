# settings

## Overview

What an encoder is built from. The `weights` section is the `WeightsSettings` of ModelDownloader and the `execution` section the `RuntimeSettings` of InferenceEngine, the same for every model.

## Components

| Component | Description |
| --------- | ----------- |
| [encoder.py](./encoder.py) | `EncoderSettings`, the whole: backend, weights, features, and how the encoder runs. |
| [features.py](./features.py) | `FeatureSettings`, the `features` section: which features to return. |
