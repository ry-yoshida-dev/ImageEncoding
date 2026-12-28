# preprocessing

## Overview

What is done to images before the image processor of a checkpoint, or in place of its steps.

## Components

| Component | Description |
| --------- | ----------- |
| [center_crop_fitter.py](./center_crop_fitter.py) | `CenterCropFitter`, which fits a whole image into the center an image processor would crop it to. |
