# loading

## Overview

Loading the weights of a model, as far as it is the same for every backend. What differs is in the `checkpoint_loader.py` of each folder under [backends/](../backends/README.md).

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint_loader.py](./checkpoint_loader.py) | `CheckpointLoader`, which checks the settings, says what the models return, and loads them. |
| [checkpoint_loaders/](./checkpoint_loaders/README.md) | A `CheckpointLoader` per file format. |
| [models/](./models/README.md) | What is loaded: the image model and the text model. |
