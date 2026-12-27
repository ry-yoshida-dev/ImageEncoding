from dataclasses import dataclass

from .tensor_kind import TensorKind


@dataclass(frozen=True)
class ModelTensor:
    """
    One tensor the image model returns: what it holds, of which layer.

    ``TensorLayout.tensors`` lists them in the order of the model, and ``ImageFeatures`` is arranged from them.

    Attributes
    ----------
    kind : TensorKind
        What the tensor holds.
    layer : int | None
        Requested intermediate layer, as the settings number it; None for the last layer.
    """

    kind: TensorKind
    layer: int | None = None

    @property
    def name(self) -> str:
        """
        Name of the tensor in exported models.

        Returns
        -------
        str
            The kind, such as ``class_token``, led by ``layer_<layer>_`` for an intermediate layer.
        """
        return self.kind.value if self.layer is None else f"layer_{self.layer}_{self.kind.value}"
