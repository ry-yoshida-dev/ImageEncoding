from dataclasses import dataclass

from .global_pooling import GlobalPooling
from .kind import FeatureKind
from .output import FeatureOutput


@dataclass(frozen=True, kw_only=True)
class FeatureExtraction:
    """
    Which features an encoder returns, and how they are pooled; the ``features`` section of a preset.

    Layers are numbered from ``0``, the input of the first block (embedded patches, or the CNN stem), to the output of
    the last block, or from the end with negative numbers, ``-1`` being the last. Exports bake these choices into
    their model.

    Attributes
    ----------
    layers : tuple[int, ...]
        Intermediate layers returned besides the last one, such as ``(4, 8, -2)``; empty for the last layer only.
    global_pooling : GlobalPooling
        How the last layer is pooled into the global feature; ``HEAD`` takes the model's own head.
    layer_global_pooling : GlobalPooling
        How each requested layer is pooled; any pooling but ``HEAD``.
    is_local_included : bool
        Whether local features are returned; leave them out to save memory and transfer when only global features
        are needed.
    is_l2_normalized : bool
        Whether global features and embeddings are scaled to unit length, as for cosine similarity search.
    generalized_mean_power : float
        Exponent of ``GlobalPooling.GENERALIZED_MEAN``.

    Raises
    ------
    ValueError
        If a layer repeats, ``layer_global_pooling`` is ``HEAD``, or ``generalized_mean_power`` is not positive.
    """

    layers: tuple[int, ...] = ()
    global_pooling: GlobalPooling = GlobalPooling.HEAD
    layer_global_pooling: GlobalPooling = GlobalPooling.MEAN
    is_local_included: bool = True
    is_l2_normalized: bool = False
    generalized_mean_power: float = 3.0

    def __post_init__(self) -> None:
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"layers must not repeat. got {self.layers}")
        if self.layer_global_pooling is GlobalPooling.HEAD:
            raise ValueError("only the last layer has a head; pool the requested layers another way.")
        if self.generalized_mean_power <= 0.0:
            raise ValueError(f"generalized_mean_power must be positive. got {self.generalized_mean_power}")

    @property
    def is_class_token_used(self) -> bool:
        """
        Whether a pooling reads the class token.

        Returns
        -------
        bool
            True when either pooling is ``CLASS_TOKEN``.
        """
        return GlobalPooling.CLASS_TOKEN in (self.global_pooling, self.layer_global_pooling)

    def outputs(self, is_embedding_included: bool) -> tuple[FeatureOutput, ...]:
        """
        List the outputs of the image encoder, in output order.

        Parameters
        ----------
        is_embedding_included : bool
            Whether the model embeds images into a joint image-text space.

        Returns
        -------
        tuple[FeatureOutput, ...]
            Global feature, local feature and embedding of the last layer, then the global and local feature of each
            requested layer, each when it is returned.
        """
        kinds: list[FeatureKind] = [FeatureKind.GLOBAL_FEATURE]
        if self.is_local_included:
            kinds.append(FeatureKind.LOCAL_FEATURE)
        last: list[FeatureKind] = [*kinds, FeatureKind.EMBEDDING] if is_embedding_included else kinds
        return (
            *(FeatureOutput(kind) for kind in last),
            *(FeatureOutput(kind, layer) for layer in self.layers for kind in kinds),
        )
