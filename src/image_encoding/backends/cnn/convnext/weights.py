"""
ConvNeXt and ConvNeXt V2 checkpoints published by Meta.

Every model card declares ``license: apache-2.0``. All are trained on ImageNet-1K, ConvNeXt V2 after ImageNet-21K.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_CONVNEXT: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="facebook",
    origin=WorkOrigin(
        authors="Zhuang Liu et al., Meta AI",
        project_url="https://github.com/facebookresearch/ConvNeXt",
        paper_url="https://arxiv.org/abs/2201.03545",
    ),
    weights_license=License.APACHE_2_0,
)

_CONVNEXT_V2: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="facebook",
    origin=WorkOrigin(
        authors="Sanghyun Woo et al., Meta AI",
        project_url="https://github.com/facebookresearch/ConvNeXt-V2",
        paper_url="https://arxiv.org/abs/2301.00808",
    ),
    weights_license=License.APACHE_2_0,
)

CONVNEXT_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _CONVNEXT.weights(
            "convnext-tiny-224",
            "754ee4efa2810dce51a80eff8b21737c8da9a92f",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="cccd7740d4b807d0442d17a08c0e36ddc1911aa27625b94b65b5a3cc76c94414",
                    size_bytes=114377888,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="441f982e839a9ea96df7c1678422dc4e65cd5632731a6957f6aa03728195423d",
                    size_bytes=69640,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="fd575b890da5a949493e1d1e7a70bfcb9e4b99fe444004d2dbfa253add254741",
                    size_bytes=266,
                ),
            ),
            (DatasetTerms.IMAGENET_1K,),
        ),
        _CONVNEXT.weights(
            "convnext-base-224",
            "b796aecf21f04476f2c4badc408b274c10cace9a",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="9d610857ec4e2ebb6c987e796c64f898526e2e447c5ea38cf528ec6bd1492caf",
                    size_bytes=354407128,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="763aca37138829654bf222c4cff01cbb9802008b25a7df11e09bcb03e8525511",
                    size_bytes=69643,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="fd575b890da5a949493e1d1e7a70bfcb9e4b99fe444004d2dbfa253add254741",
                    size_bytes=266,
                ),
            ),
            (DatasetTerms.IMAGENET_1K,),
        ),
        _CONVNEXT_V2.weights(
            "convnextv2-base-22k-224",
            "758ff0922dc09136abb55774e7f8b1e1bd0dc344",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="8937dc20b1d7a63ea628752315a89b9a4fc0f58bf78b3299041e99c0ad3f93bb",
                    size_bytes=354917376,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="dac818f34972086f8171c444adac7752e13466b201eee2e248768597aa114732",
                    size_bytes=69727,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="9ef34d18dbf7909143a91f05ad23457180fcfed05034bf94843f300e32a9b968",
                    size_bytes=352,
                ),
            ),
            (DatasetTerms.IMAGENET_21K, DatasetTerms.IMAGENET_1K),
        ),
    )
)
