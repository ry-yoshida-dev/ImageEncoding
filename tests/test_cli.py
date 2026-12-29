import io
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from inference_engine import Device, Precision
from model_downloader import ModelDownloader
from PIL import Image
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import save_checkpoint
from transformers import CLIPImageProcessor

from image_encoding import ENCODER_PRESETS, EncoderLoader, EncoderSettings
from image_encoding.cli import EncodeCommand
from image_encoding.preprocessing import ShortSideResize


def _config(tmp_path: Path) -> Path:
    path: Path = tmp_path / "encoder.yaml"
    checkpoint: Path = save_checkpoint(TinyArchitecture.CLIP, tmp_path / "checkpoint")
    path.write_text(
        f"encoder:\n  backend: clip\n  weights:\n    name: {checkpoint}\n  execution:\n    device: cpu\n",
        encoding="utf-8",
    )
    return path


def _refuse_access(_: Path, __: int) -> bool:
    return False


def test_writes_one_file_per_image_and_texts(tmp_path: Path) -> None:
    images: Path = tmp_path / "images"
    images.mkdir()
    for name, image in zip(("first", "second"), random_images((40, 30), (20, 50)), strict=True):
        image.save(images / f"{name}.png")
    (images / "broken.png").write_bytes(b"not an image")
    output: Path = tmp_path / "features"
    arguments: list[str] = [
        str(images),
        "--config",
        str(_config(tmp_path)),
        "--layers",
        "1",
        "--output-directory",
        str(output),
    ]
    warnings: io.StringIO = io.StringIO()
    EncodeCommand.run([*arguments, "--texts", "a photo of a cat", "dog"], io.StringIO(), warnings)
    assert "skipped 1 of 3" in warnings.getvalue()
    assert sorted(path.name for path in output.iterdir()) == ["first.npz", "second.npz", "texts.npz"]
    with np.load(output / "first.npz") as arrays:
        assert set(arrays.files) == {
            "global_feature",
            "local_feature_map",
            "layer_1_global_feature",
            "layer_1_local_feature_map",
        }
        assert arrays["global_feature"].shape == (8,)
        assert arrays["local_feature_map"].shape == (16, 4, 4)
    with np.load(output / "texts.npz") as arrays:
        assert arrays["embedding"].shape == (2, 8)
        assert list(arrays["text"]) == ["a photo of a cat", "dog"]


def test_lists_presets() -> None:
    output: io.StringIO = io.StringIO()
    EncodeCommand.run(["--list-presets"], output, io.StringIO())
    assert "dino/v2_base" in output.getvalue().splitlines()


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--texts", "cat"],
        ["--preset", "dino/v2_base", "--texts", "cat"],
        ["--preset", "clip/unknown", "--texts", "cat"],
        ["missing.png", "--preset", "clip/openai_vit_b16"],
    ],
)
def test_refuses_invalid_arguments(arguments: list[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        EncodeCommand.run([*arguments, "--output-directory", str(tmp_path)], io.StringIO(), io.StringIO())


def test_refuses_an_image_whose_features_the_texts_would_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Texts.npz and texts.npz are one file on the usual file systems of macOS and Windows.
    image: Path = tmp_path / "Texts.png"
    random_images((8, 8))[0].save(image)
    arguments: list[str] = [str(image), "--preset", "clip/openai_vit_b16", "--output-directory", str(tmp_path)]
    with pytest.raises(SystemExit):
        EncodeCommand.run([*arguments, "--texts", "cat"], io.StringIO(), io.StringIO())
    assert "collide with texts.npz" in capsys.readouterr().err


def test_names_the_file_it_cannot_read(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arguments: list[str] = ["--config", str(tmp_path / "missing.yaml"), "--texts", "cat"]
    with pytest.raises(SystemExit):
        EncodeCommand.run([*arguments, "--output-directory", str(tmp_path)], io.StringIO(), io.StringIO())
    assert "missing.yaml" in capsys.readouterr().err.splitlines()[-1]


def test_refuses_to_replace_an_image(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    image: Path = tmp_path / "photo.png"
    random_images((8, 8))[0].save(image)
    before: bytes = image.read_bytes()
    output: Path = tmp_path / "features"
    output.mkdir()
    (output / "photo.npz").symlink_to(image)
    arguments: list[str] = [str(image), "--config", str(_config(tmp_path)), "--output-directory", str(output)]
    with pytest.raises(SystemExit):
        EncodeCommand.run(arguments, io.StringIO(), io.StringIO())
    assert "photo.npz is one of the images" in capsys.readouterr().err
    assert image.read_bytes() == before
    # Files of an earlier run are replaced as before.
    for _ in range(2):
        EncodeCommand.run([*arguments[:-1], str(tmp_path / "again")], io.StringIO(), io.StringIO())
    assert (tmp_path / "again" / "photo.npz").is_file()


@pytest.mark.parametrize("is_file", [True, False])
def test_refuses_an_unusable_output_directory_before_loading(
    is_file: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output: Path = tmp_path / "features"
    if is_file:
        output.write_text("notes", encoding="utf-8")
    else:
        output.mkdir()
        # Permissions do not bind the superuser some machines run tests as.
        monkeypatch.setattr(os, "access", _refuse_access)
    with pytest.raises(SystemExit):
        EncodeCommand.run(
            ["--preset", "clip/openai_vit_b16", "--texts", "cat", "--output-directory", str(output)],
            io.StringIO(),
            io.StringIO(),
        )
    message: str = capsys.readouterr().err.splitlines()[-1]
    assert str(output) in message
    assert "cannot be loaded" not in message


@pytest.mark.parametrize(
    ("options", "reason"),
    [(["--layers", "9"], "layer 9 is out of range"), (["--device", "cpu", "--precision", "float16"], "float16")],
)
def test_says_why_the_encoder_cannot_be_loaded(
    options: list[str], reason: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments: list[str] = ["--config", str(_config(tmp_path)), "--texts", "cat", "--output-directory", str(tmp_path)]
    with pytest.raises(SystemExit):
        EncodeCommand.run([*arguments, *options], io.StringIO(), io.StringIO())
    message: str = capsys.readouterr().err.splitlines()[-1]
    assert "the encoder cannot be loaded" in message
    assert reason in message


def test_scales_every_vector_to_unit_length_on_request(tmp_path: Path) -> None:
    image: Path = tmp_path / "photo.png"
    random_images((40, 30))[0].save(image)
    output: Path = tmp_path / "features"
    arguments: list[str] = [str(image), "--config", str(_config(tmp_path)), "--output-directory", str(output)]
    EncodeCommand.run(
        [*arguments, "--layers", "1", "--l2-normalized", "--texts", "a photo of a cat"], io.StringIO(), io.StringIO()
    )
    with np.load(output / "photo.npz") as arrays:
        for name in ("global_feature", "layer_1_global_feature"):
            assert np.linalg.norm(arrays[name]) == pytest.approx(1.0, abs=1e-5)
    with np.load(output / "texts.npz") as arrays:
        assert np.linalg.norm(arrays["embedding"][0]) == pytest.approx(1.0, abs=1e-5)


def test_skips_images_of_more_than_8_bits(tmp_path: Path) -> None:
    images: Path = tmp_path / "images"
    images.mkdir()
    random_images((8, 8))[0].save(images / "color.png")
    Image.fromarray(np.full((8, 8), 40000, dtype=np.uint16)).save(images / "deep.png")
    output: Path = tmp_path / "features"
    warnings: io.StringIO = io.StringIO()
    EncodeCommand.run(
        [str(images), "--config", str(_config(tmp_path)), "--output-directory", str(output)], io.StringIO(), warnings
    )
    assert "deep.png" in warnings.getvalue()
    assert [path.name for path in output.iterdir()] == ["color.npz"]


def test_skips_images_too_elongated_for_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images: Path = tmp_path / "images"
    images.mkdir()
    for name, image in zip(("a", "b", "c"), random_images((8, 8), (1, 101), (9, 9)), strict=True):
        image.save(images / f"{name}.png")
    config: Path = _config(tmp_path)
    CLIPImageProcessor(size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32}).save_pretrained(
        tmp_path / "checkpoint"
    )
    monkeypatch.setattr(ShortSideResize, "MAXIMUM_PIXELS", 32 * 32 * 100)
    output: Path = tmp_path / "features"
    warnings: io.StringIO = io.StringIO()
    EncodeCommand.run(
        [str(images), "--config", str(config), "--output-directory", str(output)], io.StringIO(), warnings
    )
    assert f"skipping {images / 'b.png'}: an image of 1x101 is too elongated" in warnings.getvalue()
    assert "skipped 1 of 3 image files." in warnings.getvalue()
    assert sorted(path.name for path in output.iterdir()) == ["a.npz", "c.npz"]


def test_refuses_images_of_one_name(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for folder in ("first", "second"):
        (tmp_path / folder).mkdir()
        random_images((8, 8))[0].save(tmp_path / folder / "photo.png")
    images: list[str] = [str(tmp_path / "first"), str(tmp_path / "second")]
    options: list[str] = ["--preset", "clip/openai_vit_b16", "--output-directory", str(tmp_path / "features")]
    with pytest.raises(SystemExit):
        EncodeCommand.run([*images, *options, "--device", "cpu", "--offline"], io.StringIO(), io.StringIO())
    assert "overwrite each other's output" in capsys.readouterr().err


def test_options_override_the_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[EncoderSettings] = []

    def record(settings: EncoderSettings, _: ModelDownloader) -> None:
        loaded.append(settings)
        raise RuntimeError("not loaded in this test.")

    monkeypatch.setattr(EncoderLoader, "load", record)
    arguments: list[str] = ["--preset", "clip/openai_vit_b16", "--texts", "cat", "--output-directory", str(tmp_path)]
    options: list[str] = ["--batch-size", "3", "--device", "mps", "--precision", "float16", "--layers", "4", "-2"]
    for given in (arguments, [*arguments, *options]):
        with pytest.raises(SystemExit):
            EncodeCommand.run(given, io.StringIO(), io.StringIO())
    preset: EncoderSettings = ENCODER_PRESETS.load("clip/openai_vit_b16")
    assert loaded == [
        preset,
        replace(
            preset,
            features=replace(preset.features, layers=(4, -2)),
            execution=replace(preset.execution, batch_size=3, device=Device.MPS, precision=Precision.FLOAT16),
        ),
    ]
