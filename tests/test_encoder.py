import math
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Unpack, cast, overload

import numpy as np
import pytest
import torch
from array_type import Float32Array, Float64Array, Int64Array
from geometry.planar import Box2DFormat, Boxes2D
from image_container import ChannelOrder, ImageBatch
from image_tools import WholePixelCropper
from inference_engine import Device, Precision, RuntimeSettings, TorchModelRuntime
from model_downloader import WeightsSettings
from PIL import Image
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import TOKEN_LIMIT, save_checkpoint, tiny_model, tiny_settings
from transformers import (
    BaseImageProcessor,
    BatchEncoding,
    CLIPImageProcessor,
    PreTrainedModel,
    PreTrainedTokenizerFast,
    ViTImageProcessor,
)
from transformers.processing_utils import ImagesKwargs

from image_encoding import (
    EncoderLoader,
    EncoderSettings,
    FeatureSettings,
    ImageEncoder,
    ImageFeatures,
    TextEncoder,
)
from image_encoding.preprocessing import ShortSideResize


def _refuse_to_run(runtime: TorchModelRuntime, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    raise AssertionError("the model must not run.")


@pytest.mark.parametrize(
    "architecture", [TinyArchitecture.RESNET, TinyArchitecture.CLIP, TinyArchitecture.SIGLIP_2_NAFLEX]
)
def test_batches_do_not_change_features(architecture: TinyArchitecture, tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(architecture, tmp_path))
    images: list[Image.Image] = random_images((40, 30), (31, 64), (32, 32), (90, 20), (50, 50))
    together: ImageFeatures[Float32Array] = encoder.encode_images(images)
    assert together.image_count == 5
    for row, image in enumerate(images):
        alone: dict[str, Float32Array] = encoder.encode(image).to_model_tensors()
        for output, values in together.to_model_tensors().items():
            np.testing.assert_allclose(values[row], alone[output][0], atol=1e-5)
    assert [features.image_count for features in encoder.iter_encode_images(iter(images))] == [2, 2, 1]


def test_tensors_and_images_give_the_same_features(tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    images: list[Image.Image] = random_images((40, 30), (3, 64), (1, 1))
    tensors: list[torch.Tensor] = [torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1) for image in images]
    expected: Float32Array = encoder.encode_images(images).global_feature
    for features in (encoder.encode_tensors(tensors), encoder.encode_tensors(images)):
        assert features.global_feature.dtype == torch.float32
        np.testing.assert_allclose(features.global_feature, expected, atol=1e-6)
    batch: torch.Tensor = torch.stack([tensors[0], tensors[0]])
    np.testing.assert_allclose(encoder.encode_tensors(batch).global_feature[1], expected[0], atol=1e-6)


def test_boxes_are_encoded_as_their_crops(tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    images: list[Image.Image] = random_images((40, 30), (31, 64))
    corners: Float64Array = np.asarray([[2.5, 40.0, 20.0, 60.2], [-5.0, 3.0, 12.0, 99.0], [0.0, 0.0, 31.0, 64.0]])
    indices: Int64Array = np.asarray([1, 0, 1], dtype=np.int64)
    crops: list[Image.Image] = [images[1].crop((2, 40, 20, 61)), images[0].crop((0, 3, 12, 30)), images[1]]
    expected: Float32Array = encoder.encode_images(crops).global_feature
    boxes: Boxes2D[Float64Array] = Boxes2D(corners, Box2DFormat.XYXY)
    np.testing.assert_allclose(encoder.encode_boxes(images, boxes, indices).global_feature, expected, atol=1e-6)
    for channel_order in (ChannelOrder.RGB, ChannelOrder.BGR):
        features: ImageFeatures[torch.Tensor] = encoder.encode_box_tensors(
            ImageBatch.from_inputs(images, channel_order=channel_order),
            Boxes2D(torch.from_numpy(corners), Box2DFormat.XYXY),
            torch.from_numpy(indices),
        )
        np.testing.assert_allclose(features.global_feature, expected, atol=1e-6)


def test_refuses_unusable_boxes(tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    images: ImageBatch = ImageBatch.from_inputs(random_images((40, 30)))
    boxes: Boxes2D[torch.Tensor] = Boxes2D(torch.tensor([[0.0, 0.0, 8.0, 8.0]]), Box2DFormat.XYXY)
    indices: torch.Tensor = torch.tensor([0])
    with pytest.raises(ValueError, match="at least one box"):
        encoder.encode_box_tensors(images, boxes[:0], indices[:0])
    with pytest.raises(ValueError, match="image_indices"):
        encoder.encode_box_tensors(images, boxes, torch.tensor([0, 0]))
    with pytest.raises(ValueError, match="rgb or bgr"):
        encoder.encode_box_tensors(
            ImageBatch.from_tensor(images.pixels, channel_order=ChannelOrder.HSV), boxes, indices
        )


@pytest.mark.parametrize("index", [-1, 1])
def test_refuses_an_index_without_an_image(index: int, tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    images: list[Image.Image] = random_images((40, 30))
    corners: Float64Array = np.asarray([[0.0, 0.0, 8.0, 8.0]])
    with pytest.raises(IndexError, match="image_indices"):
        encoder.encode_boxes(images, Boxes2D(corners, Box2DFormat.XYXY), np.asarray([index], dtype=np.int64))
    with pytest.raises(IndexError, match="image_indices"):
        encoder.encode_box_tensors(
            ImageBatch.from_inputs(images), Boxes2D(torch.from_numpy(corners), Box2DFormat.XYXY), torch.tensor([index])
        )


@pytest.mark.parametrize("is_box_shown_whole", [True, False])
def test_the_ends_of_a_tall_box_count_unless_the_settings_cut_them_off(
    is_box_shown_whole: bool, tmp_path: Path
) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.CLIP, tmp_path)
    encoder: ImageEncoder = replace(
        EncoderLoader.load(replace(settings, is_box_shown_whole=is_box_shown_whole)),
        image_processor=CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}),
    )
    dark: Image.Image = Image.new("RGB", (80, 180))
    lit: Image.Image = dark.copy()
    lit.paste((255, 255, 255), (10, 0, 70, 40))
    boxes: Boxes2D[Float64Array] = Boxes2D(np.asarray([[10.0, 0.0, 70.0, 180.0]] * 2), Box2DFormat.XYXY)
    vectors: Float32Array = encoder.encode_boxes([dark, lit], boxes, np.arange(2)).global_feature
    assert bool(np.abs(vectors[0] - vectors[1]).max() > 1e-3) is is_box_shown_whole


def test_a_fitted_box_is_not_resized_and_cropped_again(tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.CLIP, tmp_path))
    enlarging, exact = (
        replace(
            encoder,
            image_processor=CLIPImageProcessor(size={"shortest_edge": side}, crop_size={"height": 32, "width": 32}),
        )
        for side in (36, 32)
    )
    images: list[Image.Image] = random_images((64, 64))
    boxes: Boxes2D[Float64Array] = Boxes2D(np.asarray([[0.0, 0.0, 64.0, 64.0]]), Box2DFormat.XYXY)
    # All of a square image fills the crop, as it does for a processor that cuts nothing off.
    np.testing.assert_allclose(
        enlarging.encode_boxes(images, boxes, np.zeros(1, dtype=np.int64)).global_feature,
        exact.encode_images(images).global_feature,
        atol=1e-6,
    )


def test_boxes_are_cropped_from_one_image_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    batch_sizes: list[int] = []
    crop = WholePixelCropper.crop

    def record(images: ImageBatch, boxes: Boxes2D[torch.Tensor], image_indices: torch.Tensor) -> list[torch.Tensor]:
        batch_sizes.append(len(images.sizes))
        return crop(images, boxes, image_indices)

    monkeypatch.setattr(WholePixelCropper, "crop", staticmethod(record))
    boxes: Boxes2D[Float64Array] = Boxes2D(np.asarray([[0.0, 0.0, 8.0, 8.0]] * 5), Box2DFormat.XYXY)
    indices: Int64Array = np.asarray([2, 0, 2, 0, 2], dtype=np.int64)
    features: ImageFeatures[Float32Array] = encoder.encode_boxes(
        random_images((40, 30), (31, 64), (32, 32)), boxes, indices
    )
    assert features.image_count == 5
    assert batch_sizes == [1, 1]


@pytest.mark.parametrize("is_cropping", [True, False])
def test_boxes_do_not_keep_their_images_in_memory(
    is_cropping: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extra_bytes: list[int] = []
    process_image: Callable[..., torch.Tensor] = cast(Callable[..., torch.Tensor], ViTImageProcessor.process_image)

    def record(processor: ViTImageProcessor, image: torch.Tensor, **options: Unpack[ImagesKwargs]) -> torch.Tensor:
        extra_bytes.append(image.untyped_storage().nbytes() - image.numel())
        return process_image(processor, image, **options)

    monkeypatch.setattr(ViTImageProcessor, "process_image", record)
    encoder: ImageEncoder = replace(
        EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path)),
        image_processor=ViTImageProcessor(
            size={"shortest_edge": 32} if is_cropping else {"height": 32, "width": 32},
            crop_size={"height": 32, "width": 32},
            do_center_crop=is_cropping,
        ),
    )
    boxes: Boxes2D[Float64Array] = Boxes2D(np.asarray([[4.0, 4.0, 12.0, 20.0]] * 3), Box2DFormat.XYXY)
    encoder.encode_boxes(random_images((40, 30), (31, 64), (50, 50)), boxes, np.arange(3))
    assert extra_bytes == [0, 0, 0]


@pytest.mark.parametrize("channel_order", [ChannelOrder.RGB, ChannelOrder.BGR])
def test_fitted_boxes_give_the_same_features_from_the_host_and_the_device(
    channel_order: ChannelOrder, tmp_path: Path
) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.CLIP, tmp_path)
    CLIPImageProcessor(size={"shortest_edge": 36}, crop_size={"height": 32, "width": 32}).save_pretrained(tmp_path)
    encoder: ImageEncoder = EncoderLoader.load(settings)
    images: list[Image.Image] = random_images((40, 30), (31, 64), (8, 900))
    corners: Float64Array = np.asarray(
        [[2.5, 40.0, 20.0, 60.2], [-5.0, 3.0, 12.0, 99.0], [3.2, 0.0, 3.9, 900.0], [50.0, 50.0, 60.0, 60.0]]
    )
    indices: Int64Array = np.asarray([1, 0, 2, 0], dtype=np.int64)
    expected: ImageFeatures[Float32Array] = encoder.encode_boxes(images, Boxes2D(corners, Box2DFormat.XYXY), indices)
    features: ImageFeatures[torch.Tensor] = encoder.encode_box_tensors(
        ImageBatch.from_inputs(images, channel_order=channel_order),
        Boxes2D(torch.from_numpy(corners), Box2DFormat.XYXY),
        torch.from_numpy(indices),
    )
    for name, values in features.to_model_tensors().items():
        np.testing.assert_allclose(values, expected.to_model_tensors()[name], atol=1e-5)
    alone: ImageFeatures[Float32Array] = encoder.encode_boxes(
        images, Boxes2D(corners[2:3], Box2DFormat.XYXY), indices[2:3]
    )
    np.testing.assert_allclose(alone.global_feature[0], expected.global_feature[2], atol=1e-5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs a GPU")
def test_features_stay_on_the_device(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.VIT, tmp_path)
    crops: list[torch.Tensor] = [torch.randint(0, 256, (3, 60, 24), dtype=torch.uint8, device="mps") for _ in range(3)]
    on_device: EncoderSettings = EncoderSettings(
        backend=settings.backend,
        weights=settings.weights,
        features=settings.features,
        execution=RuntimeSettings(device=Device.MPS),
    )
    features: ImageFeatures[torch.Tensor] = EncoderLoader.load(on_device).encode_tensors(crops)
    assert features.global_feature.device.type == "mps"
    expected: ImageFeatures[torch.Tensor] = EncoderLoader.load(settings).encode_tensors([crop.cpu() for crop in crops])
    np.testing.assert_allclose(features.cpu().global_feature, expected.global_feature, atol=2e-2)


@pytest.mark.parametrize(
    "images",
    [
        [],
        [torch.zeros(3, 8, 8)],
        [torch.zeros(8, 8, 3, dtype=torch.uint8)],
        [Image.new("I;16", (8, 8))],
        [torch.zeros(3, 0, 8, dtype=torch.uint8)],
        [Image.new("RGB", (0, 8))],
    ],
)
def test_refuses_unusable_images(images: list[torch.Tensor], tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    with pytest.raises(ValueError):
        encoder.encode_tensors(images)


@pytest.mark.parametrize(
    ("last", "error"),
    [
        (Image.new("I;16", (8, 8)), ValueError),
        (Image.new("RGB", (0, 8)), ValueError),
        (torch.zeros(3, 8, 8), ValueError),
        (torch.zeros(3, 8, 8, dtype=torch.uint8), TypeError),
    ],
)
@pytest.mark.parametrize("batch_size", [1, 2, 8])
def test_refuses_unusable_images_before_encoding_any(
    last: Image.Image | torch.Tensor,
    error: type[Exception],
    batch_size: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.VIT, tmp_path)
    encoder: ImageEncoder = EncoderLoader.load(
        replace(settings, execution=replace(settings.execution, batch_size=batch_size))
    )
    monkeypatch.setattr(TorchModelRuntime, "run_tensors", _refuse_to_run)
    first: list[Image.Image] = random_images((8, 8), (9, 9))
    images: list[Image.Image | torch.Tensor] = (
        [*first, last]
        if isinstance(last, Image.Image) or error is TypeError
        else [torch.zeros(3, 8, 8, dtype=torch.uint8), torch.zeros(3, 9, 9, dtype=torch.uint8), last]
    )
    with pytest.raises(error):
        encoder.encode_tensors(cast(list[Image.Image], images))
    if isinstance(last, Image.Image):
        with pytest.raises(error):
            encoder.encode_images([*first, last])
        boxes: Boxes2D[Float64Array] = Boxes2D(np.asarray([[0.0, 0.0, 8.0, 8.0]] * 3), Box2DFormat.XYXY)
        with pytest.raises(error):
            encoder.encode_boxes([*first, last], boxes, np.arange(3))


class LazyImages(Sequence[Image.Image]):
    """Makes an image each time it is asked for one, as a dataset reads files."""

    def __init__(self, widths: Sequence[int]) -> None:
        self.widths: Sequence[int] = widths
        self.read_widths: list[int] = []

    @overload
    def __getitem__(self, index: int) -> Image.Image: ...
    @overload
    def __getitem__(self, index: slice) -> "LazyImages": ...
    def __getitem__(self, index: int | slice) -> "Image.Image | LazyImages":
        if isinstance(index, slice):
            return LazyImages(self.widths[index])
        width: int = self.widths[index]
        self.read_widths.append(width)
        return Image.new("RGB", (width, 40))

    def __len__(self) -> int:
        return len(self.widths)


def test_images_of_a_lazy_sequence_are_read_once(tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.CLIP, tmp_path))
    images: LazyImages = LazyImages((40, 50, 60))
    assert encoder.encode_images(images).image_count == 3
    assert encoder.encode_tensors(images).image_count == 3
    assert images.read_widths == [40, 50, 60] * 2
    with pytest.raises(ValueError, match="must have pixels"):
        encoder.encode_images(LazyImages((40, 0)))


def test_refuses_images_too_elongated_to_resize_but_not_their_boxes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder: ImageEncoder = replace(
        EncoderLoader.load(tiny_settings(TinyArchitecture.CLIP, tmp_path)),
        image_processor=CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}),
    )
    monkeypatch.setattr(ShortSideResize, "MAXIMUM_PIXELS", 32 * 32 * 100)
    ordinary, longest, too_long = random_images((8, 8), (3, 300), (3, 301))
    boxes: Boxes2D[Float64Array] = Boxes2D(
        np.asarray([[0.0, 0.0, 3.0, 301.0], [0.0, 9.0, 3.0, 20.0]]), Box2DFormat.XYXY
    )
    assert encoder.encode_images([ordinary, longest]).image_count == 2
    assert encoder.encode_boxes([too_long], boxes, np.zeros(2, dtype=np.int64)).image_count == 2
    monkeypatch.setattr(TorchModelRuntime, "run_tensors", _refuse_to_run)
    with pytest.raises(ValueError, match="3x301 is too elongated"):
        encoder.encode_images([ordinary, too_long])
    with pytest.raises(ValueError, match="3x301 is too elongated"):
        encoder.encode_tensors([torch.zeros(3, 8, 8, dtype=torch.uint8), torch.zeros(3, 301, 3, dtype=torch.uint8)])


def test_names_the_box_that_is_not_a_number_before_encoding_any(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    monkeypatch.setattr(TorchModelRuntime, "run_tensors", _refuse_to_run)
    images: list[Image.Image] = random_images((40, 30), (31, 64), (8, 8))
    corners: Float64Array = np.asarray([[0.0, 0.0, 8.0, 8.0]] * 5)
    corners[3, 2] = np.nan
    indices: Int64Array = np.asarray([0, 0, 1, 2, 1], dtype=np.int64)
    with pytest.raises(ValueError, match=r"nan in rows \[3\]"):
        encoder.encode_boxes(images, Boxes2D(corners, Box2DFormat.XYXY), indices)
    with pytest.raises(ValueError, match=r"nan in rows \[3\]"):
        encoder.encode_box_tensors(
            ImageBatch.from_inputs(images),
            Boxes2D(torch.from_numpy(corners), Box2DFormat.XYXY),
            torch.from_numpy(indices),
        )


def test_unit_length_features(tmp_path: Path) -> None:
    feature_settings: FeatureSettings = FeatureSettings(layers=(1,))
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.CLIP, tmp_path, feature_settings))
    features: ImageFeatures[Float32Array] = encoder.encode_images(random_images((40, 30)))
    assert encoder.text_encoder is not None
    for vectors in (
        features.l2_normalized_global_feature,
        features.last.l2_normalized_global_feature,
        features.layer(1).l2_normalized_global_feature,
        encoder.text_encoder.encode(["cat"], is_l2_normalized=True),
    ):
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


@pytest.mark.parametrize("architecture", [TinyArchitecture.CLIP, TinyArchitecture.SIGLIP])
def test_texts_are_prepared_as_the_model_was_trained(architecture: TinyArchitecture, tmp_path: Path) -> None:
    text_encoder: TextEncoder | None = EncoderLoader.load(tiny_settings(architecture, tmp_path)).text_encoder
    assert text_encoder is not None
    assert text_encoder.token_limit == TOKEN_LIMIT
    is_case_ignored: bool = architecture is TinyArchitecture.SIGLIP
    embeddings: Float32Array = text_encoder.encode(["a photo of a CAT", "a photo of a cat"], batch_size=1)
    assert np.allclose(embeddings[0], embeddings[1], atol=1e-6) is is_case_ignored


@pytest.mark.parametrize("architecture", [TinyArchitecture.CLIP, TinyArchitecture.SIGLIP])
def test_the_trained_scale_and_bias_are_read_from_the_checkpoint(
    architecture: TinyArchitecture, tmp_path: Path
) -> None:
    settings: EncoderSettings = tiny_settings(architecture, tmp_path)
    model: PreTrainedModel = tiny_model(architecture)
    is_biased: bool = architecture is TinyArchitecture.SIGLIP
    with torch.no_grad():
        model.get_parameter("logit_scale").fill_(math.log(50.0))
        if is_biased:
            model.get_parameter("logit_bias").fill_(-7.5)
    model.save_pretrained(tmp_path)
    text_encoder: TextEncoder | None = EncoderLoader.load(settings).text_encoder
    assert text_encoder is not None
    assert text_encoder.logit_scale == pytest.approx(50.0, rel=1e-5)
    assert text_encoder.logit_bias == (-7.5 if is_biased else 0.0)


def test_long_texts_are_cut_or_refused(tmp_path: Path) -> None:
    text_encoder: TextEncoder | None = EncoderLoader.load(tiny_settings(TinyArchitecture.CLIP, tmp_path)).text_encoder
    assert text_encoder is not None
    longest: str = " ".join(["cat"] * (TOKEN_LIMIT - 1))
    long_text: str = f"{longest} cat dog"
    np.testing.assert_allclose(text_encoder.encode([long_text]), text_encoder.encode([longest]), atol=1e-6)
    text_encoder.encode([longest], is_truncated=False)
    with pytest.raises(ValueError, match="16 tokens. got 18"):
        text_encoder.encode(["dog", long_text], is_truncated=False)
    with pytest.raises(ValueError):
        text_encoder.encode([])
    with pytest.raises(TypeError, match="sequence of strings"):
        text_encoder.encode("a photo of a cat")
    for batch_size in (0, -1):
        with pytest.raises(ValueError, match="batch_size must be positive"):
            text_encoder.encode(["cat"], batch_size=batch_size)


def test_threads_do_not_share_the_state_of_the_tokenizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text_encoder: TextEncoder | None = EncoderLoader.load(tiny_settings(TinyArchitecture.CLIP, tmp_path)).text_encoder
    assert text_encoder is not None
    texts: list[str] = ["cat", "a photo of a dog"]
    expected: Float32Array = text_encoder.encode(texts)
    tokenize: Callable[..., BatchEncoding] = cast(Callable[..., BatchEncoding], PreTrainedTokenizerFast.__call__)
    running: list[int] = []
    overlaps: list[int] = []

    def record(tokenizer: PreTrainedTokenizerFast, *arguments: object, **options: object) -> BatchEncoding:
        overlaps.append(len(running))
        running.append(1)
        time.sleep(0.005)
        encoding: BatchEncoding = tokenize(tokenizer, *arguments, **options)
        running.pop()
        return encoding

    def encode(index: int) -> Float32Array:
        return text_encoder.encode(texts, is_truncated=index % 2 == 0)

    monkeypatch.setattr(PreTrainedTokenizerFast, "__call__", record)
    with ThreadPoolExecutor(4) as pool:
        embeddings: list[Float32Array] = list(pool.map(encode, range(12)))
    assert set(overlaps) == {0}
    for values in embeddings:
        np.testing.assert_allclose(values, expected, atol=1e-6)


def test_clip_without_a_processor_is_prepared_as_openai_clip(tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(TinyArchitecture.CLIP, tmp_path)
    (tmp_path / "preprocessor_config.json").unlink()
    processor: BaseImageProcessor = EncoderLoader.load(settings).image_processor
    assert isinstance(processor, CLIPImageProcessor)
    assert dict(processor.crop_size) == {"height": 32, "width": 32}


def test_pickled_weights_need_permission(tmp_path: Path) -> None:
    directory: Path = save_checkpoint(TinyArchitecture.VIT, tmp_path)
    (directory / "model.safetensors").unlink()
    torch.save(tiny_model(TinyArchitecture.VIT).state_dict(), directory / "pytorch_model.bin")
    settings: dict[bool, EncoderSettings] = {
        is_allowed: EncoderSettings(
            backend=TinyArchitecture.VIT.backend,
            weights=WeightsSettings(name=str(directory), is_pickle_allowed=is_allowed),
            execution=RuntimeSettings(device=Device.CPU),
        )
        for is_allowed in (False, True)
    }
    with pytest.raises(OSError, match="safetensors"):
        EncoderLoader.load(settings[False])
    assert EncoderLoader.load(settings[True]).encode(random_images((8, 8))[0]).image_count == 1


def test_refuses_a_precision_the_device_lacks_before_looking_for_the_weights(tmp_path: Path) -> None:
    settings: EncoderSettings = EncoderSettings(
        backend=TinyArchitecture.VIT.backend,
        weights=WeightsSettings(name=str(tmp_path / "missing")),
        execution=RuntimeSettings(device=Device.CPU, precision=Precision.FLOAT16),
    )
    with pytest.raises(ValueError, match="not supported on the CPU"):
        EncoderLoader.load(settings)


def test_refuses_a_model_that_returns_other_features_than_the_settings_ask_for(tmp_path: Path) -> None:
    encoder: ImageEncoder = EncoderLoader.load(tiny_settings(TinyArchitecture.VIT, tmp_path))
    with pytest.raises(ValueError, match="the image encoder must return"):
        replace(encoder, settings=replace(encoder.settings, features=FeatureSettings()))


def test_refuses_a_checkpoint_of_another_architecture(tmp_path: Path) -> None:
    directory: Path = save_checkpoint(TinyArchitecture.VIT, tmp_path)
    settings: EncoderSettings = EncoderSettings(
        backend=TinyArchitecture.CLIP.backend, weights=WeightsSettings(name=str(directory))
    )
    with pytest.raises(ValueError, match="is a vit checkpoint.*this one loads"):
        EncoderLoader.load(settings)


@pytest.mark.parametrize("architecture", [a for a in TinyArchitecture if a.is_joint])
def test_the_last_layer_does_not_depend_on_requested_layers(architecture: TinyArchitecture, tmp_path: Path) -> None:
    settings: EncoderSettings = tiny_settings(architecture, tmp_path)
    images: list[Image.Image] = random_images((40, 30), (31, 64))
    last_only: ImageEncoder = EncoderLoader.load(replace(settings, features=replace(settings.features, layers=())))
    expected: ImageFeatures[Float32Array] = EncoderLoader.load(settings).encode_images(images)
    features: ImageFeatures[Float32Array] = last_only.encode_images(images)
    np.testing.assert_allclose(features.global_feature, expected.global_feature, atol=1e-6)
    np.testing.assert_allclose(features.last.global_feature, expected.last.global_feature, atol=1e-6)
    assert last_only.is_grid_shared is architecture.is_grid_shared
