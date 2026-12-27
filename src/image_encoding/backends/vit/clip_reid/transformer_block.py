from collections import OrderedDict
from typing import override

import torch
from transformers.activations import QuickGELUActivation


class ClipReidTransformerBlock(torch.nn.Module):
    """
    Transformer block of CLIP with the parameter names of OpenAI's code, which CLIP-ReID checkpoints use.
    """

    def __init__(self, width: int, head_count: int) -> None:
        """
        Parameters
        ----------
        width : int
            Size of a token.
        head_count : int
            Attention heads.
        """
        super().__init__()
        self.ln_1: torch.nn.LayerNorm = torch.nn.LayerNorm(width)
        self.attn: torch.nn.MultiheadAttention = torch.nn.MultiheadAttention(width, head_count, batch_first=True)
        self.ln_2: torch.nn.LayerNorm = torch.nn.LayerNorm(width)
        self.mlp: torch.nn.Sequential = torch.nn.Sequential(
            OrderedDict[str, torch.nn.Module](
                c_fc=torch.nn.Linear(width, 4 * width),
                gelu=QuickGELUActivation(),
                c_proj=torch.nn.Linear(4 * width, width),
            )
        )

    @override
    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Update tokens of shape (B, T, D), keeping their shape.
        """
        normalized: torch.Tensor = self.ln_1(tokens)
        attended: torch.Tensor = tokens + self.attn(normalized, normalized, normalized, need_weights=False)[0]
        output: torch.Tensor = attended + self.mlp(self.ln_2(attended))
        return output
