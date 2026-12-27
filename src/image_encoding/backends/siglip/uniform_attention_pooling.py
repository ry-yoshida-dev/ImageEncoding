from typing import ClassVar, override

import torch
from transformers.models.siglip.modeling_siglip import SiglipMultiheadAttentionPoolingHead
from transformers.models.siglip2.modeling_siglip2 import Siglip2MultiheadAttentionPoolingHead


class UniformAttentionPooling(torch.nn.Module):
    """
    The attention pooling head of SigLIP with the same attention weight for every patch.

    Attending uniformly to linear values equals taking the value of the mean token, so the head reduces to the mean of
    the patch tokens through its value and output projections and its MLP, whose weights are used as they are.
    """

    VALUE_INDEX: ClassVar[int] = 2
    """Position of the value projection in the joint query, key and value weights of the attention."""

    def __init__(self, head: SiglipMultiheadAttentionPoolingHead | Siglip2MultiheadAttentionPoolingHead) -> None:
        """
        Parameters
        ----------
        head : SiglipMultiheadAttentionPoolingHead | Siglip2MultiheadAttentionPoolingHead
            Pooling head of the checkpoint.
        """
        super().__init__()
        self._head: SiglipMultiheadAttentionPoolingHead | Siglip2MultiheadAttentionPoolingHead = head

    @override
    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """
        Pool the patch tokens of each image.

        Parameters
        ----------
        tokens : torch.Tensor
            Normalized patch tokens, shape (B, N, D).
        mask : torch.Tensor | None
            One for a patch and zero for padding, shape (B, N); None without padding.

        Returns
        -------
        torch.Tensor
            Pooled features, shape (B, D).
        """
        mean: torch.Tensor
        if mask is None:
            mean = tokens.mean(dim=1)
        else:
            weights: torch.Tensor = mask.to(tokens.dtype).unsqueeze(-1)
            mean = (tokens * weights).sum(dim=1) / weights.sum(dim=1)
        attention: torch.nn.MultiheadAttention = self._head.attention
        weight: torch.Tensor = attention.in_proj_weight.chunk(3)[self.VALUE_INDEX]
        bias: torch.Tensor = attention.in_proj_bias.chunk(3)[self.VALUE_INDEX]
        attended: torch.Tensor = attention.out_proj(torch.nn.functional.linear(mean, weight, bias))
        pooled: torch.Tensor = attended + self._head.mlp(self._head.layernorm(attended))
        return pooled
