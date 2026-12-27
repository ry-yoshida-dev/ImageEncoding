from dataclasses import dataclass

import torch
from license_kit import License, UseAssessment
from model_downloader import DownloadedModel, ModelCatalog, ModelDownloader
from model_loader import StateDictLoader


@dataclass(frozen=True, eq=False)
class ReidCheckpoint:
    """
    A training checkpoint of a person re-identification project: one pickled file of tensors by parameter name.

    Pinned checkpoints are verified against their digest and scanned by ModelDownloader before they are opened. Every
    checkpoint is read by ``StateDictLoader``, which admits tensors in plain containers only; the format of PyTorch
    before 1.6 is read of pinned ones alone.

    Attributes
    ----------
    state : dict[str, torch.Tensor]
        Parameters by name, without the ``module.`` prefix ``DataParallel`` saves them with.
    use_assessment : UseAssessment | None
        Assessment of the intended use; None when the downloader has no use policy.
    """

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
        loader: StateDictLoader = StateDictLoader(is_legacy_format_allowed=model.weights is not None)
        return cls(state=loader.load(model.path), use_assessment=model.assessment)
