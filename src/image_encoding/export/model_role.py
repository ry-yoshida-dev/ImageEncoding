from enum import StrEnum


class ModelRole(StrEnum):
    """
    Models of an exported encoder, which name their files or Triton models.

    Attributes
    ----------
    IMAGE_ENCODER : str
        From preprocessed images to the features the settings ask for.
    TEXT_ENCODER : str
        From tokens to text embeddings; only for joint image-text checkpoints.
    """

    IMAGE_ENCODER = "image_encoder"
    TEXT_ENCODER = "text_encoder"
