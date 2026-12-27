from typing import ClassVar, override

import torch

from .model import SiglipImageModel


class NaflexImageModel(SiglipImageModel):
    """
    The image side of SigLIP 2 NaFlex, which reads flattened patches, padded to the most an image may have.

    Every image has its own patch grid, so its patch tokens are kept in one row, with a mask of the padding, for pooling
    only.
    """

    INPUT_NAMES: ClassVar[tuple[str, ...]] = ("pixel_values", "pixel_attention_mask", "spatial_shapes")
    IS_GRID_SHARED: ClassVar[bool] = False

    @override
    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        spatial_shapes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """
        Encode a batch of images cut into patches.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Flattened patches of each image, shape (B, N, P).
        pixel_attention_mask : torch.Tensor | None
            One for a patch and zero for padding, shape (B, N); must be given.
        spatial_shapes : torch.Tensor | None
            Rows and columns of the patch grid of each image, shape (B, 2); must be given.

        Returns
        -------
        tuple[torch.Tensor, ...]
            Float32 arrays, one per tensor of the layout and in their order.

        Raises
        ------
        ValueError
            If the mask or the grids are missing.
        """
        if pixel_attention_mask is None or spatial_shapes is None:
            raise ValueError("SigLIP 2 NaFlex needs pixel_attention_mask and spatial_shapes.")
        tokens, states = self._layer_tokens(
            self._layer_indices,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
            spatial_shapes=spatial_shapes,
        )
        return self._outputs(
            self._features(
                tokens,
                dict(zip(self._layer_indices, states, strict=True)),
                (1, pixel_values.shape[1]),
                pixel_attention_mask,
            )
        )
