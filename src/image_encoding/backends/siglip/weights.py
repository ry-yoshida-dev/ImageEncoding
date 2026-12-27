"""
SigLIP and SigLIP 2 checkpoints published by Google, trained on WebLI, which was never published.

Every model card declares ``license: apache-2.0``.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile

from ...pretrained.transformers import TransformersFile, TransformersPublisher

_SIGLIP: TransformersPublisher = TransformersPublisher(
    owner="google",
    origin=WorkOrigin(
        authors="Xiaohua Zhai et al., Google DeepMind",
        project_url="https://github.com/google-research/big_vision",
        paper_url="https://arxiv.org/abs/2303.15343",
    ),
    weights_license=License.APACHE_2_0,
)

_SIGLIP_2: TransformersPublisher = TransformersPublisher(
    owner="google",
    origin=WorkOrigin(
        authors="Michael Tschannen et al., Google DeepMind",
        project_url="https://github.com/google-research/big_vision",
        paper_url="https://arxiv.org/abs/2502.14786",
    ),
    weights_license=License.APACHE_2_0,
)

SIGLIP_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _SIGLIP.weights(
            "siglip-base-patch16-224",
            "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8",
                    size_bytes=812672320,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="cd85b3d28829722820bcb89a2cfbb4160e55fd359249a3044da724166a8d9688",
                    size_bytes=432,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="d11ccb80f15d358a11bdb070e92e2d889005874b7db15823d5f10d9b2533b14a",
                    size_bytes=368,
                ),
                SnapshotFile(
                    path=TransformersFile.SENTENCEPIECE,
                    sha256="1e5036bed065526c3c212dfbe288752391797c4bb1a284aa18c9a0b23fcaf8ec",
                    size_bytes=798330,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="d6423dae508cc3a129d22ea443841c111832a1a73125b8f25ea8736951698bcb",
                    size_bytes=711,
                ),
            ),
        ),
        _SIGLIP.weights(
            "siglip-so400m-patch14-384",
            "9fdffc58afc957d1a03a25b10dba0329ab15c2a3",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="ea2abad2b7f8a9c1aa5e49a244d5d57ffa71c56f720c94bc5d240ef4d6e1d94a",
                    size_bytes=3511950624,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="adc04928d8fd19a61822584fe0cf2e813e5ebac17f3e49fb1ea096860ae6457b",
                    size_bytes=576,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="f59da2f87c3cd079bd4f8f3037e81b277c60c498e279a8020331f67a5a3157e8",
                    size_bytes=368,
                ),
                SnapshotFile(
                    path=TransformersFile.SENTENCEPIECE,
                    sha256="1e5036bed065526c3c212dfbe288752391797c4bb1a284aa18c9a0b23fcaf8ec",
                    size_bytes=798330,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="d6423dae508cc3a129d22ea443841c111832a1a73125b8f25ea8736951698bcb",
                    size_bytes=711,
                ),
            ),
        ),
        _SIGLIP_2.weights(
            "siglip2-base-patch16-224",
            "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="612923381c76ec5a9bed335d1c48827e3f2e506ac31b044b63b2031fadee6a0b",
                    size_bytes=1500800904,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="fe8b5fe6d5734360678fd71c11c21e1ea3364bd8598d34295d9206335973ffd7",
                    size_bytes=253,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc",
                    size_bytes=394,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER,
                    sha256="cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
                    size_bytes=34363039,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="14afe629fe4959b9e0d51e1852b8d9f7ad074f90a1a7125a4fcdd17f06e78fc8",
                    size_bytes=47164,
                ),
            ),
        ),
        _SIGLIP_2.weights(
            "siglip2-so400m-patch14-384",
            "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="9f4f4a49f908ef0c979bce8ff5a5c0e88882dc6c5dc4304387cbbd152558e2c2",
                    size_bytes=4544143072,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="73477b47ae9a395f008f993ebd8fb5c16ce0b5e8419ffdf2f5b2183b260f9cff",
                    size_bytes=559,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="fb2817d3523ca3b666c859f15320c7138416bc38ffc515e2963f78c868c51c90",
                    size_bytes=394,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER,
                    sha256="cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322",
                    size_bytes=34363039,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="14afe629fe4959b9e0d51e1852b8d9f7ad074f90a1a7125a4fcdd17f06e78fc8",
                    size_bytes=47164,
                ),
            ),
        ),
    )
)
