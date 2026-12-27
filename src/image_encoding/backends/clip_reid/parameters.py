from dataclasses import dataclass
from typing import ClassVar, override

from license_kit import License
from model_downloader import ModelCatalog, ModelDownloader
from PIL.Image import Resampling
from transformers import ViTImageProcessor
from transformers.utils.constants import IMAGENET_STANDARD_MEAN, IMAGENET_STANDARD_STD

from ...pretrained.reid import ReidCheckpoint
from ..loaded_models import LoadedModels
from ..parameters import EncoderParameters
from .model import ClipReidImageModel
from .weights import CLIP_REID_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class ClipReidParameters(EncoderParameters):
    """
    Parameters of CLIP-ReID with a Vision Transformer.

    Person crops are resized to 256x128 without keeping their aspect ratio and scaled to ``[-1, 1]``, as the authors
    test. ``weights`` of the settings is a name of catalog weights or a local ``.pth`` file.

    Attributes
    ----------
    is_layer_normalized : bool
        Whether the final layer norm is applied to the requested intermediate layers too.
    """

    WEIGHTS: ClassVar[ModelCatalog] = CLIP_REID_WEIGHTS
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = True
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    is_layer_normalized: bool = True

    @override
    def load(self, weights: str, weights_license: License | None, model_downloader: ModelDownloader) -> LoadedModels:
        checkpoint: ReidCheckpoint = ReidCheckpoint.load(self.WEIGHTS, weights, weights_license, model_downloader)
        return LoadedModels(
            image_model=ClipReidImageModel.from_state(checkpoint.state, self.is_layer_normalized),
            image_processor=ViTImageProcessor(
                size={"height": 256, "width": 128},
                resample=Resampling.BILINEAR,
                image_mean=IMAGENET_STANDARD_MEAN,
                image_std=IMAGENET_STANDARD_STD,
            ),
            text_model=None,
            use_assessment=checkpoint.use_assessment,
        )
