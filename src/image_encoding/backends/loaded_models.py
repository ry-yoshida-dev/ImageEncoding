from dataclasses import dataclass

from license_kit import UseAssessment
from transformers import BaseImageProcessor

from ..model_interfaces.image import ImageModel
from ..model_interfaces.text import TextModel


@dataclass(frozen=True, eq=False)
class LoadedModels:
    """
    What a backend loads from a checkpoint, before it is placed on a device or exported.

    Attributes
    ----------
    image_model : ImageModel
        Image side of the checkpoint, returning the features it was loaded for.
    image_processor : BaseImageProcessor
        Resizing and normalization the checkpoint was trained with.
    text_model : TextModel | None
        Text side of the checkpoint; None for backends without a joint image-text space.
    use_assessment : UseAssessment | None
        Assessment of the intended use; None when the downloader has no use policy.
    """

    image_model: ImageModel
    image_processor: BaseImageProcessor
    text_model: TextModel | None
    use_assessment: UseAssessment | None
