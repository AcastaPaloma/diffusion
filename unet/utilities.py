import torch
import torch.nn as nn

class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        # Single fused projection creates Q, K, V in one matrix multiply
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        attn_out, _ = self.attn(q, k, v)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x