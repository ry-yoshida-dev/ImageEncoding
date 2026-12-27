from enum import StrEnum


class ImageModelInput(StrEnum):
    """
    Image processor arrays an image model reads, named as the processors of ``transformers`` and exported models do.

    Attributes
    ----------
    PIXEL_VALUES : str
        Resized and normalized images, shape (B, 3, H, W), or flattened patches for SigLIP 2 NaFlex, shape (B, N, P).
    PIXEL_ATTENTION_MASK : str
        One for a patch and zero for padding, shape (B, N), for SigLIP 2 NaFlex only.
    SPATIAL_SHAPES : str
        Rows and columns of the patch grid of each image, shape (B, 2), for SigLIP 2 NaFlex only.
    """

    PIXEL_VALUES = "pixel_values"
    PIXEL_ATTENTION_MASK = "pixel_attention_mask"
    SPATIAL_SHAPES = "spatial_shapes"
