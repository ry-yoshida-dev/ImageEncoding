"""
CLIP-ReID ViT-B/16 trained on MSMT17 from the weights of OpenAI's CLIP, published by its authors on Google Drive.

The code is under the MIT license, and the weights are linked from its README without a license of their own; CLIP is
under the MIT license. Google Drive states no digest, so the one here is of the file downloaded in December 2026.
"""

from file_downloader import GoogleDriveSource, RemoteFile
from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, ModelWeights, WeightFormat

CLIP_REID_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        ModelWeights(
            name="clip-reid-vit-b16-msmt17",
            files=(
                RemoteFile(
                    filename="MSMT17_clipreid_ViT-B-16_60.pth",
                    sources=(GoogleDriveSource("1BVaZo93kOksYLjFNH3Gf7JxIbPlWSkcO"),),
                    sha256="9974ef57c418e8c88e59581f66f3f53fbe02f879311f7438009f84fd150b1c63",
                    size_bytes=511251513,
                ),
            ),
            weight_format=WeightFormat.PICKLE,
            weights_license=License.MIT,
            origin=WorkOrigin(
                authors="Siyuan Li et al., East China Normal University",
                project_url="https://github.com/Syliz517/CLIP-ReID",
                paper_url="https://arxiv.org/abs/2211.13977",
            ),
            training_datasets=(DatasetTerms.MSMT17,),
        ),
    )
)
