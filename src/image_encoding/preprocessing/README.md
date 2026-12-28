# preprocessing

## Overview

What is done to images before the image processor of a checkpoint, which resizes and normalizes them.

## Components

| Component | Description |
| --------- | ----------- |
| [center_crop_padder.py](./center_crop_padder.py) | `CenterCropPadder`, margins that keep an image whole through the center crop of an image processor. |
