from dataclasses import dataclass

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import HubSnapshot, ModelWeights, SnapshotFile, WeightFormat


@dataclass(frozen=True, kw_only=True)
class TransformersPublisher:
    """
    An account of the Hugging Face Hub publishing checkpoints of one model, whose origin and license they share.

    Attributes
    ----------
    owner : str
        Account name of the repositories, such as ``"facebook"``.
    origin : WorkOrigin
        Authors, project and paper of the model.
    weights_license : License
        License the weights are published under.
    """

    owner: str
    origin: WorkOrigin
    weights_license: License

    def weights(
        self,
        name: str,
        revision: str,
        files: tuple[SnapshotFile, ...],
        training_datasets: tuple[DatasetTerms, ...] = (),
    ) -> ModelWeights:
        """
        Declare the weights of one repository.

        Parameters
        ----------
        name : str
            Repository name without its owner, which also names the weights.
        revision : str
            Commit the files were read at.
        files : tuple[SnapshotFile, ...]
            Files ``from_pretrained`` reads, the weights first.
        training_datasets : tuple[DatasetTerms, ...]
            Published datasets the weights were trained on, whose terms bear on them.

        Returns
        -------
        ModelWeights
            Pinned weights.
        """
        return ModelWeights.from_hub_snapshot(
            name=name,
            snapshot=HubSnapshot(repository_id=f"{self.owner}/{name}", revision=revision, files=files),
            weight_format=WeightFormat.SAFETENSORS,
            weights_license=self.weights_license,
            origin=self.origin,
            training_datasets=training_datasets,
        )
