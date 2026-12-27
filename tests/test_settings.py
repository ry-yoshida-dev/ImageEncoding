from dataclasses import replace
from pathlib import Path

import pytest
from dictconfig_handler import DictConfigHandler
from file_downloader import FileDownloader
from hydra import compose, initialize_config_dir
from license_kit import IntendedUse, License, UsePolicy, UseRestrictionError
from model_downloader import ModelDownloader
from omegaconf import DictConfig

from image_encoding import (
    ENCODER_PRESETS,
    ClipEmbeddingPooling,
    ClipParameters,
    EncoderBackend,
    EncoderSettings,
    FeatureExtraction,
    GlobalPooling,
)


def test_parameters_build_the_dataclass_of_the_backend() -> None:
    settings: EncoderSettings = EncoderSettings(
        backend=EncoderBackend.CLIP, parameters={"embedding_pooling": "patch_mean"}, weights="folder"
    )
    assert settings.backend_parameters == ClipParameters(embedding_pooling=ClipEmbeddingPooling.PATCH_MEAN)
    assert replace(settings, parameters={}).backend_parameters == ClipParameters()
    with pytest.raises(ValueError):
        EncoderSettings(backend=EncoderBackend.OSNET_AIN, parameters={"revision": None}, weights="file")


def test_refuses_invalid_settings() -> None:
    for weights, batch_size in ((" ", 1), ("folder", 0)):
        with pytest.raises(ValueError):
            EncoderSettings(backend=EncoderBackend.CLIP, weights=weights, batch_size=batch_size)
    with pytest.raises(ValueError, match="class token"):
        EncoderSettings(
            backend=EncoderBackend.SIGLIP,
            weights="folder",
            features=FeatureExtraction(global_pooling=GlobalPooling.CLASS_TOKEN),
        )
    with pytest.raises(ValueError, match="licensing"):
        EncoderSettings(backend=EncoderBackend.CLIP, weights="clip-vit-base-patch16", weights_license=License.MIT)


@pytest.mark.parametrize("name", ENCODER_PRESETS.names())
def test_presets_name_pinned_weights_and_every_parameter(name: str) -> None:
    settings: EncoderSettings = ENCODER_PRESETS.load(name)
    assert name.startswith(f"{settings.backend}/")
    assert settings.weights in settings.backend_parameters.WEIGHTS
    assert set(settings.parameters) == set(vars(settings.backend_parameters))


def test_every_pinned_checkpoint_has_a_preset() -> None:
    preset_weights: set[str] = {ENCODER_PRESETS.load(name).weights for name in ENCODER_PRESETS.names()}
    assert preset_weights == {name for backend in EncoderBackend for name in backend.parameters_type.WEIGHTS.names}


def test_hydra_composes_a_preset(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        "defaults:\n  - config@_global_: clip/openai_vit_b16\n  - _self_\n"
        + "hydra:\n  searchpath:\n    - pkg://image_encoding\nencoder:\n  batch_size: 4\n",
        encoding="utf-8",
    )
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        config: DictConfig = compose(config_name="config")
    settings: EncoderSettings = DictConfigHandler(cfg=config).build_dataclass(EncoderSettings, key="encoder")
    assert settings == replace(ENCODER_PRESETS.load("clip/openai_vit_b16"), batch_size=4)


PRODUCT: IntendedUse = IntendedUse(
    is_commercial=True,
    is_research_only=False,
    is_used_for_ai_training=False,
    is_modified=False,
    is_combined=False,
    is_redistributed=False,
    is_offered_over_network=False,
)


@pytest.mark.parametrize(
    "name", ["osnet_ain/x1_0_msmt17", "clip_reid/vit_b16_msmt17", "vision_transformer/dinov2_small"]
)
def test_commercial_use_the_terms_do_not_allow_is_refused_before_download(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*arguments: object) -> None:
        raise AssertionError("downloaded")

    monkeypatch.setattr(FileDownloader, "download", refuse)
    settings: EncoderSettings = ENCODER_PRESETS.load(name)
    with pytest.raises(UseRestrictionError):
        settings.build(ModelDownloader(use_policy=UsePolicy(intended_use=PRODUCT)))
    with pytest.raises(AssertionError, match="downloaded"):
        settings.build(ModelDownloader(use_policy=UsePolicy(intended_use=PRODUCT, is_unspecified_accepted=True)))
