from dataclasses import replace
from typing import cast

import numpy as np
import pytest
import torch
from array_type import Float32Array
from inference_engine import Device
from model_downloader import HubSnapshot, ModelDownloader
from model_loader import StateDictLoader
from PIL import Image
from reid_reference import osnet_ain
from sample_images import random_images
from transformers import AutoImageProcessor, BaseImageProcessor, Dinov2Model

from image_encoding import ENCODER_PRESETS, EncoderSettings, ImageEncoder, ImageFeatures
from image_encoding.backends.cnn.osnet_ain.weights import OSNET_AIN_WEIGHTS

pytestmark = pytest.mark.pretrained


def test_dinov2_head_is_the_pooler_output() -> None:
    settings: EncoderSettings = replace(ENCODER_PRESETS.load("dino/v2_small"), device=Device.CPU)
    images: list[Image.Image] = random_images((320, 240))
    snapshot: HubSnapshot | None = settings.backend_parameters.WEIGHTS.get(settings.weights).snapshot
    assert snapshot is not None
    processor: BaseImageProcessor = cast(
        BaseImageProcessor, AutoImageProcessor.from_pretrained(snapshot.repository_id, revision=snapshot.revision)
    )
    model: torch.nn.Module = Dinov2Model.from_pretrained(snapshot.repository_id, revision=snapshot.revision).eval()
    with torch.inference_mode():
        reference: torch.Tensor = model(**processor(images=images, return_tensors="pt")).pooler_output
    np.testing.assert_allclose(settings.build().encode_images(images).global_feature, reference, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("name", ["clip/openai_vit_b32", "siglip/v2_base_patch16_224"])
def test_joint_space_ranks_the_matching_text_first(name: str) -> None:
    encoder: ImageEncoder = ENCODER_PRESETS.load(name).build()
    assert encoder.text_encoder is not None
    embedding: Float32Array | None = encoder.encode(Image.new("RGB", (224, 224), (255, 0, 0))).embedding
    assert embedding is not None
    texts: Float32Array = encoder.text_encoder.encode(["a plain red square", "a photo of a dog on the beach"])
    scores: Float32Array = encoder.text_encoder.joint_space.scores(embedding, texts)
    assert scores[0, 0] > scores[0, 1]


@pytest.mark.parametrize(("name", "size"), [("osnet_ain/x1_0_msmt17", 512), ("clip_reid/vit_b16_msmt17", 1280)])
def test_reid_vectors_have_unit_length(name: str, size: int) -> None:
    features: ImageFeatures[Float32Array] = (
        ENCODER_PRESETS.load(name).build().encode_images(random_images((60, 150), (128, 256)))
    )
    assert features.global_feature.shape == (2, size)
    np.testing.assert_allclose(np.linalg.norm(features.global_feature, axis=1), 1.0, atol=1e-4)


def test_osnet_ain_weights_fit_the_reference() -> None:
    settings: EncoderSettings = replace(ENCODER_PRESETS.load("osnet_ain/x1_0_msmt17"), device=Device.CPU)
    encoder: ImageEncoder = settings.build()
    images: list[Image.Image] = random_images((60, 150), (128, 256))
    reference: torch.nn.Module = osnet_ain()
    state: dict[str, torch.Tensor] = StateDictLoader(is_legacy_format_allowed=True).load(
        ModelDownloader().resolve(OSNET_AIN_WEIGHTS, settings.weights).path
    )
    # The published classifier tells the identities of MSMT17 apart, the reference a few; neither is evaluated.
    reference.load_state_dict(
        {
            name: values if name.startswith("classifier.") else state[name]
            for name, values in reference.state_dict().items()
        }
    )
    assert state.keys() == reference.state_dict().keys()
    with torch.inference_mode():
        expected: torch.Tensor = reference(encoder.image_processor(images=images, return_tensors="pt")["pixel_values"])
    np.testing.assert_allclose(
        encoder.encode_images(images).global_feature, torch.nn.functional.normalize(expected), atol=1e-4
    )
