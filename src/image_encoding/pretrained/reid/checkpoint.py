import pickle
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import IO, ClassVar, cast

import torch
from license_kit import License, UseAssessment
from model_downloader import DownloadedModel, ModelCatalog, ModelDownloader

from .legacy_unpickler import LegacyCheckpointUnpickler


@dataclass(frozen=True, eq=False)
class ReidCheckpoint:
    """
    A training checkpoint of a person re-identification project: one pickled file of tensors by parameter name.

    Pinned checkpoints are verified against their digest and scanned by ModelDownloader before they are opened. Every
    checkpoint is unpickled with ``weights_only=True``, which admits tensors and plain containers only, except pinned
    ones in the format of PyTorch before 1.6, for which ``torch.load`` refuses that option since PyTorch 2.16; those go
    through ``LegacyCheckpointUnpickler``, which admits no more. Other checkpoints in that format are refused, whichever
    PyTorch is installed.

    Attributes
    ----------
    state : dict[str, torch.Tensor]
        Parameters by name, without the ``module.`` prefix ``DataParallel`` saves them with.
    use_assessment : UseAssessment | None
        Assessment of the intended use; None when the downloader has no use policy.
    """

    NESTED_STATE_KEY: ClassVar[str] = "state_dict"
    PARALLEL_PREFIX: ClassVar[str] = "module."

    state: dict[str, torch.Tensor]
    use_assessment: UseAssessment | None

    @classmethod
    def load(
        cls,
        catalog: ModelCatalog,
        weights: str,
        weights_license: License | None,
        model_downloader: ModelDownloader,
    ) -> "ReidCheckpoint":
        """
        Check the intended use of a checkpoint, then download and read it.

        Parameters
        ----------
        catalog : ModelCatalog
            Pinned weights of the backend.
        weights : str
            Name of catalog weights, or path of a local checkpoint file.
        weights_license : License | None
            License of a local checkpoint; None checks it as undeclared.
        model_downloader : ModelDownloader
            Downloader with its Hub settings and use policy.

        Returns
        -------
        ReidCheckpoint
            Tensors of the checkpoint on the CPU.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If ``weights`` is neither a catalog name nor an existing file.
        pickle.UnpicklingError
            If the checkpoint holds more than tensors in plain containers, or is not pinned and in the format of
            PyTorch before 1.6.
        TypeError
            If the checkpoint is not a mapping of names to tensors.
        """
        model: DownloadedModel = model_downloader.resolve(catalog, weights, licensing=weights_license)
        content: Mapping[str, object] = cls._read(model.path, is_pinned=model.weights is not None)
        nested: object = content.get(cls.NESTED_STATE_KEY, content)
        if not isinstance(nested, Mapping):
            raise TypeError(f"{cls.NESTED_STATE_KEY} of {weights} must be a mapping. got {type(nested).__name__}")
        state: dict[str, torch.Tensor] = {}
        for name, value in cast(Mapping[str, object], nested).items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"{weights} must map names to tensors. got {type(value).__name__} for {name!r}")
            state[name.removeprefix(cls.PARALLEL_PREFIX)] = value
        return cls(state=state, use_assessment=model.assessment)

    @classmethod
    def _read(cls, path: Path, is_pinned: bool) -> Mapping[str, object]:
        content: object
        if zipfile.is_zipfile(path):
            content = torch.load(path, map_location="cpu", weights_only=True)
        elif is_pinned:
            content = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
                pickle_module=SimpleNamespace(
                    __name__=LegacyCheckpointUnpickler.__name__,
                    Unpickler=LegacyCheckpointUnpickler,
                    load=cls._load_legacy,
                ),
            )
        else:
            raise pickle.UnpicklingError(
                f"{path} is not in the zip format of PyTorch 1.6 and later, which only pinned weights may lack. "
                + "If you trust the file, load it with torch.load and save it again with torch.save."
            )
        if not isinstance(content, Mapping):
            raise TypeError(f"{path} must hold a mapping. got {type(content).__name__}")
        return cast(Mapping[str, object], content)

    @staticmethod
    def _load_legacy(file: IO[bytes], encoding: str) -> object:
        content: object = LegacyCheckpointUnpickler(file, encoding=encoding).load()
        return content
