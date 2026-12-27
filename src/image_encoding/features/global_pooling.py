from enum import StrEnum


class GlobalPooling(StrEnum):
    """
    How one layer is summarized into one global feature per image.

    Attributes
    ----------
    HEAD : str
        The model's own head, for the last layer only: the class token after the final layer norm (ViT, DINOv2,
        DINOv3, CLIP), the attention pooling head (SigLIP), or the model pooling of the last feature map (CNNs).
    CLASS_TOKEN : str
        The class token of the layer; only for models that have one.
    MEAN : str
        Mean of the local features over the grid.
    MAX : str
        Maximum of each channel over the grid.
    GENERALIZED_MEAN : str
        Generalized mean (GeM), ``mean(x ** p) ** (1 / p)`` over the grid with features clamped to be positive, moving
        from the mean (``p = 1``) towards the maximum as ``p`` grows; ``p = 3`` is common for retrieval.
    """

    HEAD = "head"
    CLASS_TOKEN = "class_token"
    MEAN = "mean"
    MAX = "max"
    GENERALIZED_MEAN = "generalized_mean"
