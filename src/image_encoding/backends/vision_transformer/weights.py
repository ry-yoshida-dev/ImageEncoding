"""
ViT checkpoints published by Google, and DINOv2 checkpoints published by Meta.

Every model card declares ``license: apache-2.0``. ViT is trained on ImageNet-21K, and ``vit-base-patch16-224`` then on
ImageNet-1K. DINOv2 is self-supervised on LVD-142M, which contains ImageNet-21K and the ImageNet-1K training split
(Oquab et al., 2023, Table 15).

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile

from ...pretrained.transformers import TransformersFile, TransformersPublisher

_VIT: TransformersPublisher = TransformersPublisher(
    owner="google",
    origin=WorkOrigin(
        authors="Alexey Dosovitskiy et al., Google Research",
        project_url="https://github.com/google-research/vision_transformer",
        paper_url="https://arxiv.org/abs/2010.11929",
    ),
    weights_license=License.APACHE_2_0,
)

_DINOV2: TransformersPublisher = TransformersPublisher(
    owner="facebook",
    origin=WorkOrigin(
        authors="Maxime Oquab et al., Meta AI",
        project_url="https://github.com/facebookresearch/dinov2",
        paper_url="https://arxiv.org/abs/2304.07193",
    ),
    weights_license=License.APACHE_2_0,
)

VISION_TRANSFORMER_WEIGHTS: ModelCatalog = ModelCatalog(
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
        _DINOV2.weights(
            "dinov2-small",
            "ed25f3a31f01632728cabb09d1542f84ab7b0056",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
                    size_bytes=88249960,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
                    size_bytes=547,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
                    size_bytes=436,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _DINOV2.weights(
            "dinov2-base",
            "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841",
                    size_bytes=346345912,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="f7ff4cfa73d2f70647dbf6950541ad25d73082d54c2e7e9bded160c7656b2a70",
                    size_bytes=548,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
                    size_bytes=436,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _DINOV2.weights(
            "dinov2-large",
            "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23",
                    size_bytes=1217522888,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="12df51c069a2dc1305e34ba71ef58bc2407ea553b75f4722a1715c1bce3bbed0",
                    size_bytes=549,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
                    size_bytes=436,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _DINOV2.weights(
            "dinov2-giant",
            "611a9d42f2335e0f921f1e313ad3c1b7178d206d",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="917d3c470db999d32a312f8542149be91c7cbac61ee8fb4b67ae3d82b79ce21f",
                    size_bytes=4546005432,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="15d2e68b709674c0eb9bb5cc8b73e57ebe9a169a425bef224f46ae10053806a2",
                    size_bytes=548,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
                    size_bytes=436,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _DINOV2.weights(
            "dinov2-with-registers-small",
            "0d9846e56b43a21fa46d7f3f5070f0506a5795a9",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="78e7f952c5af83cf6da38f08ff52b062bbe00c1adf39c4c7e0361969f27abae7",
                    size_bytes=88256200,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="ae98d74b7fc56b1138ce06940184aa886370b9b1686f9239d30eeb6ef1a2cb37",
                    size_bytes=1001,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
                    size_bytes=436,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _DINOV2.weights(
            "dinov2-with-registers-base",
            "a1d738ccfa7ae170945f210395d99dde8adb1805",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="7a6f7b3b9fa4b8732e707476a03cd6cdce210048582f21aafb7991c17d98e362",
                    size_bytes=346358296,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="6af60aa760138fc90db0ba37b7701730b140b9bf1742514412d03050e72bf7e0",
                    size_bytes=1002,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
                    size_bytes=436,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _DINOV2.weights(
            "dinov2-with-registers-large",
            "e4c89a4e05589de9b3e188688a303d0f3c04d0f3",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b",
                    size_bytes=1217539376,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="03eee42f646659a9480f8911a81fdd81efeedd7ff39083c8e36398068daf72f5",
                    size_bytes=1003,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
                    size_bytes=436,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
        _DINOV2.weights(
            "dinov2-with-registers-giant",
            "8d0d49f77fb8b5dd78842496ff14afe7dd4d85cb",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051",
                    size_bytes=4546030112,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="1140c60f69c16db9074cf46c1a85fff505f9b47591030cf19c01f929e8018aec",
                    size_bytes=1002,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="14e780d86fa1861f8751f868d7f45425b5feb55c38ca26f152ca5097ab30f828",
                    size_bytes=436,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
    )
)
