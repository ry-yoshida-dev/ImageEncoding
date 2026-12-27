# reid

## Overview

Training checkpoints of person re-identification projects: pickled `.pth` files, opened without running code from them.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint.py](./checkpoint.py) | `ReidCheckpoint`, the tensors of a file by parameter name, read by the `StateDictLoader` of ModelLoader. |
| [msmt17_terms.py](./msmt17_terms.py) | `MSMT17_TERMS`, the terms of the dataset both re-identification models are trained on. |
