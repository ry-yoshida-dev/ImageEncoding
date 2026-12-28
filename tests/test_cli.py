import io
from pathlib import Path

import numpy as np
import pytest
from sample_images import random_images
from tiny_architecture import TinyArchitecture
from tiny_checkpoints import save_checkpoint

from image_encoding.cli import EncodeCommand


def _config(tmp_path: Path) -> Path:
    path: Path = tmp_path / "encoder.yaml"
    checkpoint: Path = save_checkpoint(TinyArchitecture.CLIP, tmp_path / "checkpoint")
    path.write_text(
        f"encoder:\n  backend: clip\n  weights:\n    name: {checkpoint}\n  execution:\n    device: cpu\n",
        encoding="utf-8",
    )
    return path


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
