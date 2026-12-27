from dataclasses import dataclass

from .kind import FeatureKind


@dataclass(frozen=True)
class FeatureOutput:
    """
    One output of the image encoder: which feature of which layer.

    ``FeatureExtraction.outputs`` lists them in output order; ``FeatureExtractor`` computes that list and
    ``ImageFeatures`` is read from it.

    Attributes
    ----------
    kind : FeatureKind
        What the output holds.
    layer : int | None
        Requested intermediate layer, as the settings number it; None for the last layer.
    """

    kind: FeatureKind
    layer: int | None = None

    @property
    def name(self) -> str:
        """
        Name of the output in exported models and written files.

        Returns
        -------
        str
            The kind, such as ``global_feature``, led by ``layer_<layer>_`` for an intermediate layer.
        """
        return self.kind.value if self.layer is None else f"layer_{self.layer}_{self.kind.value}"
