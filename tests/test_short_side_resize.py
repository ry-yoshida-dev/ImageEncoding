import pytest
from image_tools import ImageSize
from transformers import (
    BaseImageProcessor,
    BitImageProcessor,
    CLIPImageProcessor,
    ConvNextImageProcessor,
    Siglip2ImageProcessor,
    ViTImageProcessor,
)

from image_encoding.preprocessing import ShortSideResize


@pytest.mark.parametrize(
    ("processor", "short_side", "longest"),
    [
        (CLIPImageProcessor(size={"shortest_edge": 224}), 224, 3566),
        (BitImageProcessor(size={"shortest_edge": 256}), 256, 2730),
        (ConvNextImageProcessor(size={"shortest_edge": 224}, crop_pct=0.875), 256, 2730),
    ],
    ids=lambda value: type(value).__name__,
)
def test_refuses_images_from_the_length_on_that_takes_too_much_memory(
    processor: BaseImageProcessor, short_side: int, longest: int
) -> None:
    resize: ShortSideResize | None = ShortSideResize.from_image_processor(processor)
    assert resize is not None
    assert resize.short_side == short_side
    for shorter_side in (1, 7):
        resize.check(ImageSize(width=shorter_side, height=shorter_side * longest))
        resize.check(ImageSize(width=shorter_side * longest, height=shorter_side))
        with pytest.raises(ValueError, match=f"at most {longest} times"):
            resize.check(ImageSize(width=shorter_side, height=shorter_side * (longest + 1)))
        with pytest.raises(ValueError, match="too elongated"):
            resize.check(ImageSize(width=shorter_side * (longest + 1), height=shorter_side))
    resize.check(ImageSize(width=100_000, height=100_000))


@pytest.mark.parametrize(
    "processor",
    [
        ViTImageProcessor(size={"height": 224, "width": 224}),
        Siglip2ImageProcessor(patch_size=16, max_num_patches=256),
        ConvNextImageProcessor(size={"shortest_edge": 384}),
        CLIPImageProcessor(size={"shortest_edge": 224}, do_resize=False),
    ],
    ids=lambda processor: type(processor).__name__,
)
def test_processors_that_bound_the_long_side_take_any_image(processor: BaseImageProcessor) -> None:
    assert ShortSideResize.from_image_processor(processor) is None
