from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class FeatureSettings:
    """
    Which features an encoder returns; the ``features`` section of a preset.

    Layers are numbered from ``0``, the input of the first block (embedded patches, or the CNN stem), to the output of
    the last block, or from the end with negative numbers, ``-1`` being the last. Exports bake these choices into
    their model.

    Attributes
    ----------
    layers : tuple[int, ...]
        Intermediate layers returned besides the last one, such as ``(4, 8, -2)``; empty for the last layer only.
    is_local_included : bool
        Whether local features are returned; leave them out to save memory and transfer when only global features
        are needed.
    is_l2_normalized : bool
        Whether global features and embeddings are scaled to unit length, as for cosine similarity search.

    Raises
    ------
    ValueError
        If a layer repeats.
    """

    layers: tuple[int, ...] = ()
    is_local_included: bool = True
    is_l2_normalized: bool = False

    def __post_init__(self) -> None:
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"layers must not repeat. got {self.layers}")
