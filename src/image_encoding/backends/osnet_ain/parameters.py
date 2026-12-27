from dataclasses import dataclass
from typing import ClassVar, override

from license_kit import License
from model_downloader import ModelCatalog, ModelDownloader
from PIL.Image import Resampling
from transformers import ViTImageProcessor
from transformers.utils.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from ...pretrained.reid import ReidCheckpoint
from ..loaded_models import LoadedModels
from ..parameters import EncoderParameters
from .model import OsnetAinImageModel
from .weights import OSNET_AIN_WEIGHTS


@dataclass(frozen=True, kw_only=True)
class OsnetAinParameters(EncoderParameters):
    """
    Parameters of OSNet-AIN x1.0: none, since the network and its preprocessing are fixed.

    Person crops are resized to 256x128 without keeping their aspect ratio and normalized with the ImageNet mean and
    deviation, as Torchreid tests. ``weights`` of the settings is a name of catalog weights or a local ``.pth`` file.
    """

    WEIGHTS: ClassVar[ModelCatalog] = OSNET_AIN_WEIGHTS
    IS_CLASS_TOKEN_INCLUDED: ClassVar[bool] = False
    IS_JOINT_SPACE_INCLUDED: ClassVar[bool] = False

    @override
    def load(self, weights: str, weights_license: License | None, model_downloader: ModelDownloader) -> LoadedModels:
        checkpoint: ReidCheckpoint = ReidCheckpoint.load(self.WEIGHTS, weights, weights_license, model_downloader)
        return LoadedModels(
            image_model=OsnetAinImageModel.from_state(checkpoint.state),
            image_processor=ViTImageProcessor(
                size={"height": 256, "width": 128},
                resample=Resampling.BILINEAR,
                image_mean=IMAGENET_DEFAULT_MEAN,
                image_std=IMAGENET_DEFAULT_STD,
            ),
            text_model=None,
            use_assessment=checkpoint.use_assessment,
        )
