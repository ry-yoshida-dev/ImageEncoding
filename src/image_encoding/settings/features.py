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
    is_layer_normalized : bool
        Whether the final layer norm of a Vision Transformer is applied to the requested intermediate layers too. CNNs
        have none, so they refuse False.
    is_patch_mean_embedded : bool
        Whether CLIP and SigLIP embed the mean of the patch tokens, which weighs every region alike, instead of the
        class token or attention pooling they were trained with. The other backends refuse it.

    Raises
    ------
    ValueError
        If a layer repeats.
    """

    layers: tuple[int, ...] = ()
    is_local_included: bool = True
    is_layer_normalized: bool = True
    is_patch_mean_embedded: bool = False

    def __post_init__(self) -> None:
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"layers must not repeat. got {self.layers}")
