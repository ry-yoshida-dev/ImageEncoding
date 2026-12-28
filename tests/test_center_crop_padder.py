import pytest
import torch
from transformers import (
    BaseImageProcessor,
    BitImageProcessor,
    CLIPImageProcessor,
    ConvNextImageProcessor,
    Siglip2ImageProcessor,
    ViTImageProcessor,
)

from image_encoding.preprocessing import CenterCropPadder

CROPPING_PROCESSORS: list[BaseImageProcessor] = [
    CLIPImageProcessor(size={"shortest_edge": 224}, crop_size={"height": 224, "width": 224}),
    BitImageProcessor(size={"shortest_edge": 256}, crop_size={"height": 224, "width": 224}),
    ConvNextImageProcessor(size={"shortest_edge": 224}, crop_pct=0.875),
]


@pytest.mark.parametrize("processor", CROPPING_PROCESSORS, ids=lambda processor: type(processor).__name__)
@pytest.mark.parametrize(("height", "width"), [(300, 100), (100, 300), (90, 90), (1, 1), (7, 640)])
def test_padded_images_are_shown_whole(processor: BaseImageProcessor, height: int, width: int) -> None:
    padder: CenterCropPadder | None = CenterCropPadder.from_image_processor(processor)
    assert padder is not None
    canvas: torch.Tensor = padder.pad(torch.zeros((3, height, width), dtype=torch.uint8))
    scale: float = padder.short_side / min(canvas.shape[1:])
    assert height * scale <= padder.crop_height + 1e-6
    assert width * scale <= padder.crop_width + 1e-6
    assert max(height * scale / padder.crop_height, width * scale / padder.crop_width) > 0.5 or min(height, width) == 1


@pytest.mark.parametrize("processor", CROPPING_PROCESSORS, ids=lambda processor: type(processor).__name__)
def test_the_ends_of_a_tall_image_reach_the_model(processor: BaseImageProcessor) -> None:
    padder: CenterCropPadder | None = CenterCropPadder.from_image_processor(processor)
    assert padder is not None
    image: torch.Tensor = torch.zeros((3, 600, 200), dtype=torch.uint8)
    image[0, :60] = 255
    image[1, -60:] = 255
    cut: torch.Tensor = processor(images=[image], return_tensors="pt")["pixel_values"][0]
    whole: torch.Tensor = processor(images=[padder.pad(image)], return_tensors="pt")["pixel_values"][0]
    middle: int = whole.shape[2] // 2
    assert float(cut[0].max() - cut[0].min()) < 0.1
    assert float(whole[0, 10, middle] - whole[0, 112, middle]) > 1.0
    assert float(whole[1, -11, middle] - whole[1, 112, middle]) > 1.0


@pytest.mark.parametrize(
    "processor",
    [
        ViTImageProcessor(size={"height": 224, "width": 224}),
        Siglip2ImageProcessor(patch_size=16, max_num_patches=256),
        ConvNextImageProcessor(size={"shortest_edge": 384}),
    ],
    ids=lambda processor: type(processor).__name__,
)
def test_processors_that_show_images_whole_need_no_margins(processor: BaseImageProcessor) -> None:
    assert CenterCropPadder.from_image_processor(processor) is None
