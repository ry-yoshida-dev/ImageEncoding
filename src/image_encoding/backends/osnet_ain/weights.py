"""
OSNet-AIN x1.0 trained on every image of MSMT17 after ImageNet-1K, published by its author.

The code and the Hugging Face repository are under the MIT license. The digest is the Hub's LFS object id.
"""

from file_downloader import HuggingFaceSource, RemoteFile
from license_kit import DatasetTerms, License, LicenseCombination, WorkOrigin
from model_downloader import ModelCatalog, ModelWeights, WeightFormat

from ...pretrained.reid import MSMT17_TERMS

OSNET_AIN_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        ModelWeights(
            name="osnet-ain-x1.0-msmt17",
            file=RemoteFile(
                filename="osnet_ain_x1_0_msmt17.pth",
                sources=(
                    HuggingFaceSource(
                        repository_id="kaiyangzhou/osnet",
                        filename="osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_"
                        + "flip_jitter.pth",
                        revision="a5c5cc037c24235cda3b21085b93ad77c9616224",
                    ),
                ),
                sha256="8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f",
                size_bytes=17293009,
            ),
            weight_format=WeightFormat.PICKLE,
            weights_license=LicenseCombination(parts=(License.MIT, MSMT17_TERMS)),
            origin=WorkOrigin(
                authors="Kaiyang Zhou et al., University of Surrey",
                project_url="https://github.com/KaiyangZhou/deep-person-reid",
                paper_url="https://arxiv.org/abs/1910.06827",
            ),
            training_datasets=(DatasetTerms.IMAGENET_1K,),
        ),
    )
)
