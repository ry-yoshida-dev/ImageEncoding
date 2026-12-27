"""
CLIP checkpoints published by OpenAI, trained on WebImageText, which was never published.

The model cards declare no license; the weights are released under the MIT license of the project.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile

from ...pretrained.transformers import TransformersFile, TransformersPublisher

_OPENAI: TransformersPublisher = TransformersPublisher(
    owner="openai",
    origin=WorkOrigin(
        authors="Alec Radford et al., OpenAI",
        project_url="https://github.com/openai/CLIP",
        paper_url="https://arxiv.org/abs/2103.00020",
    ),
    weights_license=License.MIT,
)

CLIP_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _OPENAI.weights(
            "clip-vit-base-patch32",
            "c237dc49a33fc61debc9276459120b7eac67e7ef",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d",
                    size_bytes=605157884,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="b575ef3c36f2a057fa19e221650105052d61cc9c1a972ec15019c6261ec98770",
                    size_bytes=4186,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
                    size_bytes=316,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER,
                    sha256="b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
                    size_bytes=2224041,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="34b7336e4bee12e0a9730eaf5189f582ef3c3eea5027f65730e5717256755aad",
                    size_bytes=592,
                ),
            ),
        ),
        _OPENAI.weights(
            "clip-vit-base-patch16",
            "5ef227a78de3f75873f373246dac80def63b0003",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="846bf12e84b91c2a65b44833a915241443b39356f1000ac1345c61d7bf8a209e",
                    size_bytes=598532764,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="eaf1c9089a8553c913d27ea66407f8bfc2be9989c80c9f331ddb3d63d4c5e8ad",
                    size_bytes=4104,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
                    size_bytes=316,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER,
                    sha256="a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
                    size_bytes=2224003,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="3f74b6a4d97fee70b3b96921a687fc5e3f2fb583f5f81e7c178c0c22281beade",
                    size_bytes=905,
                ),
            ),
        ),
        _OPENAI.weights(
            "clip-vit-large-patch14",
            "32bd64288804d66eefd0ccbe215aa642df71cc41",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
                    size_bytes=1710540580,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a",
                    size_bytes=4519,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="910e70b3956ac9879ebc90b22fb3bc8a75b6a0677814500101a4c072bd7857bd",
                    size_bytes=316,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER,
                    sha256="a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
                    size_bytes=2224003,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="deef455e52fa5e8151e339add0582e4235f066009601360999d3a9cda83b1129",
                    size_bytes=905,
                ),
            ),
        ),
        _OPENAI.weights(
            "clip-vit-large-patch14-336",
            "55ac000197133e202aa4e8bafcd01bf5a7da6e49",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="f51cb7b04a2afb04828b1b8e0edc34bbf082080d098b9874f5756e7b7ba8c807",
                    size_bytes=1711853860,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="51b1c14aabcdf639c4a0370eeda1010b773bbe1df78319c7d0f5882c22ac0ac0",
                    size_bytes=4757,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="d253881f65322dc546df59cf925a408e5538b8ecb5a1b496cdd36af9992686d4",
                    size_bytes=316,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER,
                    sha256="b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
                    size_bytes=2224041,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="83cef1a5979147985887a84eda9cb13bae5f3f5413c74c92360f310a35361755",
                    size_bytes=844,
                ),
            ),
        ),
    )
)
