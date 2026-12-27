# transformers

## Overview

Checkpoint folders of Hugging Face `transformers`, from pinned weights, the Hub or the disk.

## Components

| Component | Description |
| --------- | ----------- |
| [checkpoint.py](./checkpoint.py) | `TransformersCheckpoint`, a checkpoint whose use has been checked, with its architecture, image processor and tokenizer. |
| [checkpoint_file.py](./checkpoint_file.py) | `TransformersFile`, the files of a checkpoint that are pinned. |
| [publisher.py](./publisher.py) | `TransformersPublisher`, declares the pinned weights one Hub account publishes. |
