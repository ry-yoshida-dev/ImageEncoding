from enum import StrEnum


class SiglipArchitecture(StrEnum):
    """
    Models of ``transformers`` built as SigLIP, by the ``model_type`` of their configuration.

    Attributes
    ----------
    FIXED_RESOLUTION : str
        SigLIP, and SigLIP 2 at one input size.
    NAFLEX : str
        SigLIP 2 NaFlex, which keeps the aspect ratio of every image by giving each its own patch grid.
    """

    FIXED_RESOLUTION = "siglip"
    NAFLEX = "siglip2"
