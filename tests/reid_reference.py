import importlib.util
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import cast

import torch

REFERENCE_DIRECTORY: Path = Path(__file__).parent / "reference"


def _load(name: str) -> ModuleType:
    specification: ModuleSpec | None = importlib.util.spec_from_file_location(name, REFERENCE_DIRECTORY / f"{name}.py")
    assert specification is not None and specification.loader is not None
    module: ModuleType = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def osnet_ain() -> torch.nn.Module:
    """
    Build the OSNet-AIN x1.0 of Torchreid with random weights, in evaluation mode.
    """
    torch.manual_seed(0)
    build: Callable[..., torch.nn.Module] = cast(
        Callable[..., torch.nn.Module], vars(_load("osnet_ain"))["osnet_ain_x1_0"]
    )
    model: torch.nn.Module = build(num_classes=5, pretrained=False)
    # Random statistics, so that the running averages of batch normalization matter.
    for name, values in model.named_buffers():
        if values.is_floating_point():
            values.copy_(torch.rand_like(values) + 0.5 if name.endswith("var") else torch.randn_like(values))
    return model.eval()


def clip_reid_vision_transformer(patch_size: int = 16) -> torch.nn.Module:
    """
    Build a narrow Vision Transformer of CLIP-ReID for 256x128 crops with random weights, in evaluation mode.
    """
    torch.manual_seed(0)
    build: Callable[..., torch.nn.Module] = cast(
        Callable[..., torch.nn.Module], vars(_load("clip_reid_vision_transformer"))["VisionTransformer"]
    )
    model: torch.nn.Module = build(
        h_resolution=256 // patch_size,
        w_resolution=128 // patch_size,
        patch_size=patch_size,
        stride_size=patch_size,
        width=128,
        layers=12,
        heads=2,
        output_dim=32,
    )
    return model.eval()
