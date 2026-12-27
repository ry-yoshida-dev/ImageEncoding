from enum import Enum


class ScoreActivation(Enum):
    """
    How a joint image-text model turns logits into scores, as it was trained.

    Attributes
    ----------
    SOFTMAX : str
        Softmax over the texts compared with one image, as CLIP was trained; scores of one image sum to one.
    SIGMOID : str
        Independent sigmoid per image-text pair, as SigLIP was trained.
    """

    SOFTMAX = "softmax"
    SIGMOID = "sigmoid"
