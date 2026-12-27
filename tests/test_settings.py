from dataclasses import fields, replace
from pathlib import Path
from typing import cast

import pytest
from dictconfig_handler import DictConfigHandler
from file_downloader import FileDownloader
from hydra import compose, initialize_config_dir
from license_kit import IntendedUse, License, UsePolicy, UseRestrictionError
from model_downloader import ModelDownloader
from omegaconf import DictConfig, OmegaConf

import image_encoding
from image_encoding import (
    ENCODER_PRESETS,
    EncoderBackend,
    EncoderLoader,
    EncoderSettings,
    FeatureSettings,
    WeightsSettings,
)


@pytest.mark.parametrize(
    ("backend", "weights", "features", "message"),
    [
        (
            EncoderBackend.CLIP,
            WeightsSettings(name="clip-vit-base-patch16", license=License.MIT),
            FeatureSettings(),
            "licensing",
        ),
        (EncoderBackend.OSNET_AIN, WeightsSettings(name="file", revision="main"), FeatureSettings(), "revision"),
        (
            EncoderBackend.CLIP_REID,
            WeightsSettings(name="file", is_pickle_allowed=True),
            FeatureSettings(),
            "is_pickle_allowed",
        ),
        (
            EncoderBackend.RESNET,
            WeightsSettings(name="folder"),
            FeatureSettings(is_layer_normalized=False),
            "is_layer_normalized",
        ),
        (
            EncoderBackend.VIT,
            WeightsSettings(name="folder"),
            FeatureSettings(is_patch_mean_embedded=True),
            "is_patch_mean_embedded",
        ),
    ],
)
def test_refuses_options_the_backend_would_ignore(
    backend: EncoderBackend, weights: WeightsSettings, features: FeatureSettings, message: str
) -> None:
    settings: EncoderSettings = EncoderSettings(backend=backend, weights=weights, features=features)
    with pytest.raises(ValueError, match=message):
        EncoderLoader.load(settings)


def test_refuses_weights_without_a_name() -> None:
    with pytest.raises(ValueError, match="blank"):
        WeightsSettings(name=" ")


@pytest.mark.parametrize("name", ENCODER_PRESETS.names())
def test_presets_name_pinned_weights_and_every_field(name: str) -> None:
    settings: EncoderSettings = ENCODER_PRESETS.load(name)
    assert name.startswith(f"{settings.backend}/")
    assert settings.weights.name in settings.backend.checkpoint_loader.WEIGHTS
    path: Path = Path(image_encoding.__file__).parent / "config" / f"{name}.yaml"
    document: DictConfig = cast(DictConfig, OmegaConf.load(path))
    for key, section_type in (("weights", WeightsSettings), ("features", FeatureSettings)):
        assert set(document["encoder"][key]) == {field.name for field in fields(section_type)}


def test_every_pinned_checkpoint_has_a_preset() -> None:
    preset_weights: set[str] = {ENCODER_PRESETS.load(name).weights.name for name in ENCODER_PRESETS.names()}
    assert preset_weights == {name for backend in EncoderBackend for name in backend.checkpoint_loader.WEIGHTS.names}


def test_hydra_composes_a_preset(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        "defaults:\n  - config@_global_: clip/openai_vit_b16\n  - _self_\n"
        + "hydra:\n  searchpath:\n    - pkg://image_encoding\nencoder:\n  execution:\n    batch_size: 4\n",
        encoding="utf-8",
    )
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        config: DictConfig = compose(config_name="config")
    settings: EncoderSettings = DictConfigHandler(cfg=config).build_dataclass(EncoderSettings, key="encoder")
    preset: EncoderSettings = ENCODER_PRESETS.load("clip/openai_vit_b16")
    assert settings == replace(preset, execution=replace(preset.execution, batch_size=4))


PRODUCT: IntendedUse = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=False,
    is_redistributed=False,
    is_offered_over_network=False,
)


@pytest.mark.parametrize("name", ["osnet_ain/x1_0_msmt17", "clip_reid/vit_b16_msmt17", "dino/v2_small"])
def test_commercial_use_the_terms_do_not_allow_is_refused_before_download(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*arguments: object) -> None:
        raise AssertionError("downloaded")

    monkeypatch.setattr(FileDownloader, "download", refuse)
    settings: EncoderSettings = ENCODER_PRESETS.load(name)
    with pytest.raises(UseRestrictionError):
        EncoderLoader.load(settings, ModelDownloader(use_policy=UsePolicy(intended_use=PRODUCT)))
    with pytest.raises(AssertionError, match="downloaded"):
        EncoderLoader.load(
            settings, ModelDownloader(use_policy=UsePolicy(intended_use=PRODUCT, is_unspecified_accepted=True))
        )
