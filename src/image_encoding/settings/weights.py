from dataclasses import dataclass

from license_kit import License


@dataclass(frozen=True, kw_only=True)
class WeightsSettings:
    """
    Which weights an encoder loads; the ``weights`` section of a preset.

    Attributes
    ----------
    name : str
        Name or repository id of weights the backend pins, or other weights in a form it takes: a local folder or Hub
        repository of ``transformers``, or a local ``.pth`` file for the person re-identification backends. With
        ``execution.runtime`` ``ONNX`` or ``TRITON``, a directory written by ``EncoderExporter``.
    license : License | None
        License of weights the backend does not pin, written by its SPDX identifier, e.g. ``Apache-2.0``; None checks
        them as undeclared. For an export, it applies to the weights the export was made from.
    revision : str | None
        Branch, tag or commit of a Hub repository the backend does not pin; None for ``main``.
    is_pickle_allowed : bool
        Whether a ``transformers`` checkpoint published without safetensors weights is read from its pickle, unpickling
        tensors only (``weights_only=True``); False refuses it. Pinned weights are always safetensors.

    Raises
    ------
    ValueError
        If ``name`` is blank.
    """

    name: str
    license: License | None = None
    revision: str | None = None
    is_pickle_allowed: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("the name of the weights must not be blank.")
