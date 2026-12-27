"""The packaged presets, each naming weights with the settings they run with."""

from dictconfig_handler import PresetCatalog

from .settings import EncoderSettings

ENCODER_PRESETS: PresetCatalog[EncoderSettings] = PresetCatalog(
    EncoderSettings, package="image_encoding", section="encoder"
)
"""
The YAML presets under ``config``, by ``<backend>/<name>``.

``EncoderLoader.load(ENCODER_PRESETS.load("clip/openai_vit_b16"))`` is the shortest way to an encoder, and
``load_file`` reads an edited copy of a preset.
"""
