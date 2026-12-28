from collections.abc import Mapping
from typing import ClassVar, override

import torch

from ....results import TensorLayout
from ..token_model import TokenImageModel
from .transformer_block import ClipReidTransformerBlock


class ClipReidImageModel(TokenImageModel):
    """
    The image encoder of CLIP-ReID: the Vision Transformer of CLIP on upright person crops.

    The embedding is the vector the authors evaluate (``TEST.NECK_FEAT: 'before'``): the class token after the final
    layer norm joined with its projection into the space of CLIP, 768 + 512 values for ViT-B/16, both taken before the
    BN necks, which are only used in training. Parameter names are those of the authors' checkpoints.
    """

    STATE_PREFIX: ClassVar[str] = "image_encoder."
    CAMERA_EMBEDDING_NAME: ClassVar[str] = "cv_embed"
    BLOCK_PREFIX: ClassVar[str] = "transformer.resblocks."
    HEAD_WIDTH: ClassVar[int] = 64

    def __init__(
        self,
        layout: TensorLayout,
        *,
        width: int,
        block_count: int,
        patch_size: int,
        patch_count: int,
        projection_size: int,
    ) -> None:
        """
        Parameters
        ----------
        layout : TensorLayout
            Features to return.
        width : int
            Size of a token; every 64 values make one attention head, as in CLIP.
        block_count : int
            Number of transformer blocks.
        patch_size : int
            Side of a patch in pixels.
        patch_count : int
            Patches of an image, each with its own position embedding.
        projection_size : int
            Dimension of the projected class token.
        """
        super().__init__(
            layout,
            block_count=block_count,
            patch_size=patch_size,
            leading_token_count=1,
        )
        self.conv1: torch.nn.Conv2d = torch.nn.Conv2d(3, width, patch_size, stride=patch_size, bias=False)
        self.class_embedding: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(width))
        self.positional_embedding: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(1 + patch_count, width))
        self.ln_pre: torch.nn.LayerNorm = torch.nn.LayerNorm(width)
        self.transformer: torch.nn.ModuleDict = torch.nn.ModuleDict(
            {
                "resblocks": torch.nn.ModuleList(
                    ClipReidTransformerBlock(width, width // self.HEAD_WIDTH) for _ in range(block_count)
                )
            }
        )
        self.ln_post: torch.nn.LayerNorm = torch.nn.LayerNorm(width)
        self.proj: torch.nn.Parameter = torch.nn.Parameter(torch.zeros(width, projection_size))

    @classmethod
    def from_state(cls, state: Mapping[str, torch.Tensor], layout: TensorLayout) -> "ClipReidImageModel":
        """
        Build the network from a training checkpoint, of which only the image encoder is kept.

        Parameters
        ----------
        state : Mapping[str, torch.Tensor]
            Parameters by name, whose shapes give the size of the network.
        layout : TensorLayout
            Features to return.

        Returns
        -------
        ClipReidImageModel
            Network with every parameter loaded.

        Raises
        ------
        ValueError
            If the checkpoint adds camera or viewpoint embeddings, which need to know the camera of every crop.
        KeyError
            If the checkpoint has no Vision Transformer of CLIP-ReID.
        RuntimeError
            If the parameters do not fit the network.
        """
        if cls.CAMERA_EMBEDDING_NAME in state:
            raise ValueError("CLIP-ReID checkpoints with camera or viewpoint embeddings (SIE) are not supported.")
        parameters: dict[str, torch.Tensor] = {
            name.removeprefix(cls.STATE_PREFIX): values
            for name, values in state.items()
            if name.startswith(cls.STATE_PREFIX)
        }
        width, _, patch_size, _ = parameters["conv1.weight"].shape
        blocks: set[str] = {
            name.removeprefix(cls.BLOCK_PREFIX).split(".")[0]
            for name in parameters
            if name.startswith(cls.BLOCK_PREFIX)
        }
        model: ClipReidImageModel = cls(
            layout,
            width=width,
            block_count=len(blocks),
            patch_size=patch_size,
            patch_count=parameters["positional_embedding"].shape[0] - 1,
            projection_size=parameters["proj"].shape[1],
        )
        model.load_state_dict(parameters)
        return model

    @override
    def _layer_tokens(
        self, layers: tuple[int, ...], **inputs: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        patches: torch.Tensor = self.conv1(inputs["pixel_values"]).flatten(start_dim=2).transpose(1, 2)
        class_tokens: torch.Tensor = self.class_embedding.expand(patches.shape[0], 1, -1)
        tokens: torch.Tensor = self.ln_pre(torch.cat([class_tokens, patches], dim=1) + self.positional_embedding)
        states: dict[int, torch.Tensor] = {0: tokens} if 0 in layers else {}
        for layer, block in enumerate(self.transformer["resblocks"].children(), start=1):
            tokens = block(tokens)
            if layer in layers:
                states[layer] = tokens
        return self._final_norm(tokens), tuple(states[layer] for layer in layers)

    @override
    def _final_norm(self, tokens: torch.Tensor) -> torch.Tensor:
        normalized: torch.Tensor = self.ln_post(tokens)
        return normalized

    @override
    def _embedding(self, tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        class_tokens: torch.Tensor = tokens[:, 0]
        return torch.cat([class_tokens, class_tokens @ self.proj], dim=1)
