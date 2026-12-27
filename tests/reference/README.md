# reference

## Overview

Code copied verbatim from the projects of the person re-identification backends, so that tests compare them with the original networks. Each file names its source, commit and license in its header. The folder is excluded from ruff, mypy and basedpyright and loaded with `importlib`.

## Components

| Component | Source | Description |
| --------- | ------ | ----------- |
| [osnet_ain.py](./osnet_ain.py) | [Torchreid](https://github.com/KaiyangZhou/deep-person-reid) @ f6ba78e, MIT | OSNet-AIN x1.0. |
| [clip_reid_vision_transformer.py](./clip_reid_vision_transformer.py) | [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID) @ eb1898b, MIT | The Vision Transformer of CLIP-ReID. |
