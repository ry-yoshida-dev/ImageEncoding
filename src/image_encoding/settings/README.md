# settings

## Overview

What an encoder is built from. Each section of a preset is one class here.

## Components

| Component | Description |
| --------- | ----------- |
| [encoder.py](./encoder.py) | `EncoderSettings`, the whole: backend, weights, features, and how the encoder runs. |
| [weights.py](./weights.py) | `WeightsSettings`, the `weights` section: which weights to load. |
| [features.py](./features.py) | `FeatureSettings`, the `features` section: which features to return. |
