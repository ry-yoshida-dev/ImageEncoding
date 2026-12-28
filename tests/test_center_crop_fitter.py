from typing import cast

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
from transformers.processing_utils import ImagesKwargs

from image_encoding.preprocessing import CenterCropFitter

SIZE: int = 224
CROPPING_PROCESSORS: list[BaseImageProcessor] = [
    CLIPImageProcessor(size={"shortest_edge": SIZE}, crop_size={"height": SIZE, "width": SIZE}),
    BitImageProcessor(size={"shortest_edge": 256}, crop_size={"height": SIZE, "width": SIZE}),
    ConvNextImageProcessor(size={"shortest_edge": SIZE}, crop_pct=0.875),
    ConvNextImageProcessor(size={"shortest_edge": SIZE}, crop_pct=1),
    ViTImageProcessor(
        size={"height": 256, "width": 256}, crop_size={"height": SIZE, "width": SIZE}, do_center_crop=True
    ),
]


def _fitted(processor: BaseImageProcessor, image: torch.Tensor, *, is_normalized: bool = True) -> torch.Tensor:
    """
    Pixels of an image the model is given, by the fitter of a processor and the processor.
    """
    fitter: CenterCropFitter | None = CenterCropFitter.from_image_processor(processor)
    assert fitter is not None
    options: ImagesKwargs = {"return_tensors": "pt", "do_normalize": is_normalized}
    options |= CenterCropFitter.PROCESSOR_OPTIONS
    pixels: torch.Tensor = processor(images=[fitter.fit(image)], **options)["pixel_values"]
    assert pixels.shape == (1, 3, SIZE, SIZE)
    return pixels[0]


@pytest.mark.parametrize("processor", CROPPING_PROCESSORS, ids=lambda processor: type(processor).__name__)
@pytest.mark.parametrize(
    ("height", "width"), [(300, 100), (100, 300), (90, 90), (1, 1), (15, 6), (6, 15), (31, 12), (7, 640), (4000, 5)]
)
def test_images_fill_the_long_side_and_lie_in_the_middle(
    processor: BaseImageProcessor, height: int, width: int
) -> None:
    pixels: torch.Tensor = _fitted(
        processor, torch.full((3, height, width), 255, dtype=torch.uint8), is_normalized=False
    )
    is_image: torch.Tensor = pixels.amin(dim=0) > 0.99
    rows: list[int] = cast(list[int], is_image.any(dim=1).nonzero()[:, 0].tolist())
    columns: list[int] = cast(list[int], is_image.any(dim=0).nonzero()[:, 0].tolist())
    assert max(len(rows), len(columns)) == SIZE
    for positions, side in ((rows, height), (columns, width)):
        assert len(positions) == pytest.approx(max(1.0, side * SIZE / max(height, width)), abs=0.51)
        assert 0 <= (SIZE - 1 - positions[-1]) - positions[0] <= 1


@pytest.mark.parametrize("processor", CROPPING_PROCESSORS, ids=lambda processor: type(processor).__name__)
def test_the_ends_of_a_tall_image_reach_the_model(processor: BaseImageProcessor) -> None:
    image: torch.Tensor = torch.zeros((3, 600, 200), dtype=torch.uint8)
    image[0, :20] = 255
    image[1, -20:] = 255
    whole: torch.Tensor = _fitted(processor, image)
    middle: int = SIZE // 2
    assert float(whole[0, 0, middle] - whole[0, middle, middle]) > 1.0
    assert float(whole[1, -1, middle] - whole[1, middle, middle]) > 1.0


def test_margins_have_the_mean_color_of_the_processor() -> None:
    processor: BaseImageProcessor = CLIPImageProcessor(
        size={"shortest_edge": SIZE}, crop_size={"height": SIZE, "width": SIZE}, image_mean=[0.2, 0.4, 0.8]
    )
    fitter: CenterCropFitter | None = CenterCropFitter.from_image_processor(processor)
    assert fitter is not None
    fitted: torch.Tensor = fitter.fit(torch.zeros((3, 300, 100), dtype=torch.uint8))
    assert fitted[:, 0, 0].tolist() == [51, 102, 204]


def test_an_image_the_processor_would_not_cut_is_prepared_the_same() -> None:
    processor: BaseImageProcessor = CROPPING_PROCESSORS[0]
    image: torch.Tensor = torch.randint(0, 256, (3, 130, 130), dtype=torch.uint8)
    expected: torch.Tensor = processor(images=[image], return_tensors="pt")["pixel_values"][0]
    torch.testing.assert_close(_fitted(processor, image), expected)


@pytest.mark.parametrize(
    "processor",
    [
        ViTImageProcessor(size={"height": SIZE, "width": SIZE}),
        Siglip2ImageProcessor(patch_size=16, max_num_patches=256),
        ConvNextImageProcessor(size={"shortest_edge": 384}),
        # MetaCLIP 2 at 378 pixels: stretched, then cropped to what it was stretched to.
        CLIPImageProcessor(size={"height": 378, "width": 378}, crop_size={"height": 378, "width": 378}),
    ],
    ids=lambda processor: type(processor).__name__,
)
def test_processors_that_show_images_whole_need_no_fitter(processor: BaseImageProcessor) -> None:
    assert CenterCropFitter.from_image_processor(processor) is None
