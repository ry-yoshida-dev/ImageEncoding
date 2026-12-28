"""
ViT checkpoints published by Google.

Every model card declares ``license: apache-2.0``. ViT is trained on ImageNet-21K, and ``vit-base-patch16-224`` then on
ImageNet-1K.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_VIT: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="google",
    origin=WorkOrigin(
        authors="Alexey Dosovitskiy et al., Google Research",
        project_url="https://github.com/google-research/vision_transformer",
        paper_url="https://arxiv.org/abs/2010.11929",
    ),
    weights_license=License.APACHE_2_0,
)

VIT_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _VIT.weights(
            "vit-base-patch16-224",
            "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="1cea07110a4a47edc51420b2dda6f3b8b58e7256e8f44b4ea6aa9696162ccb5d",
                    size_bytes=346293852,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="abdf73cc4ce79495a83f32a8c9265daa7a1363f5a3efa4704c88a6e7f45ad19d",
                    size_bytes=69665,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="90d1ae427c27d2b9dcb01f6a62ba96aa67aac2de1697c59cd212055b5035c4a2",
                    size_bytes=160,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _VIT.weights(
            "vit-base-patch16-224-in21k",
            "b4569560a39a0f1af58e3ddaf17facf20ab919b0",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="fd4e1169c7aa6c2dbfa8a6448be13b35abc0ee256190857c90009d12c094619b",
                    size_bytes=345579424,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="d477a481f825c170a1bb8cd5e4f5788319466ecf4ede0eb24e9cd923a9aa8fea",
                    size_bytes=502,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="90d1ae427c27d2b9dcb01f6a62ba96aa67aac2de1697c59cd212055b5035c4a2",
                    size_bytes=160,
                ),
            ),
            (DatasetTerms.IMAGENET_21K,),
        ),
        _VIT.weights(
            "vit-large-patch16-224-in21k",
            "6074eaf2211423e928c93b93ef773d5da618aa7e",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="bb92f203dc94f76fa1eb2cd9e19016ab0cd8fef300da5cd2bf350800ef2a91b9",
                    size_bytes=1217449944,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="b7d6956800cb07d4541a097d983d3ee7476ed6fb95b4e7576e9952fd2225f306",
                    size_bytes=504,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="90d1ae427c27d2b9dcb01f6a62ba96aa67aac2de1697c59cd212055b5035c4a2",
                    size_bytes=160,
                ),
            ),
            (DatasetTerms.IMAGENET_21K,),
        ),
    )
)
