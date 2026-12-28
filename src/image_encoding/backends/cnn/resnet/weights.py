"""
ResNet checkpoints published by Microsoft.

Every model card declares ``license: apache-2.0``. All are trained on ImageNet-1K.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_RESNET: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="microsoft",
    origin=WorkOrigin(
        authors="Kaiming He et al., Microsoft Research",
        project_url="https://github.com/KaimingHe/deep-residual-networks",
        paper_url="https://arxiv.org/abs/1512.03385",
    ),
    weights_license=License.APACHE_2_0,
)

RESNET_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _RESNET.weights(
            "resnet-18",
            "65a5785d9156231087c481e0c7dd33a5ff6f7e3e",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="1cf00ee468998c23d084361b02cffadabacb5074105564c596b8079f77ecb126",
                    size_bytes=46812324,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="11a01bcc873444bb433140e5f30f3687356641ed923266d738eef1c3438f6d22",
                    size_bytes=69548,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="fd575b890da5a949493e1d1e7a70bfcb9e4b99fe444004d2dbfa253add254741",
                    size_bytes=266,
                ),
            ),
            (DatasetTerms.IMAGENET_1K,),
        ),
        _RESNET.weights(
            "resnet-50",
            "34c2154c194f829b11125337b98c8f5f9965ff19",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="9c6061af1f450bb0847e529fd742aa5066017be379c71bbf5546b198e5b13a1e",
                    size_bytes=102482854,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="a1be0f56d516d0b55f9844ce0fbfe5fb359195cba6c6c102d41ae6c202c84d5e",
                    size_bytes=69556,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="fd575b890da5a949493e1d1e7a70bfcb9e4b99fe444004d2dbfa253add254741",
                    size_bytes=266,
                ),
            ),
            (DatasetTerms.IMAGENET_1K,),
        ),
        _RESNET.weights(
            "resnet-101",
            "5b977138c80713ccee33a115e91899aea7a2f9a6",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="f2957549a2feece05426879095399ded54f4ba62aef57b26b88e0c758a0f3bd0",
                    size_bytes=178701464,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="9b487dafddb10a265a6154cf6fc539ecfa2eb8542fb162fd73a91222b9b3f65a",
                    size_bytes=69557,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="fd575b890da5a949493e1d1e7a70bfcb9e4b99fe444004d2dbfa253add254741",
                    size_bytes=266,
                ),
            ),
            (DatasetTerms.IMAGENET_1K,),
        ),
    )
)
