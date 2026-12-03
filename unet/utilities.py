"""Building blocks for the denoising U-Net."""
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ResidualBlock(nn.Module):
    """Two convolutions with the time embedding added in between, plus a skip connection."""

    def __init__(self, in_channels, out_channels, time_dim=512):
        super().__init__()

        # First half
        self.norm1 = nn.GroupNorm(32, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # Maps the time embedding to one number per channel
        self.time_proj = nn.Linear(time_dim, out_channels)

        # Second half
        self.norm2 = nn.GroupNorm(32, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # Zero initialization: the block starts out returning only the skip connection
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

        # The skip connection needs a 1x1 conv only when the channel count changes
        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x, t_emb):
        """x: (B, in_channels, H, W), t_emb: (B, time_dim) -> (B, out_channels, H, W)."""
        h = self.conv1(F.silu(self.norm1(x)))               # (B, out, H, W)

        time = self.time_proj(F.silu(t_emb))                # (B, out)
        h = h + time[:, :, None, None]                      # (B, out, 1, 1) broadcasts

        h = self.conv2(F.silu(self.norm2(h)))               # (B, out, H, W)
        return self.skip(x) + h


class Attention(nn.Module):
    """Multi-head attention. Self-attention without a context, cross-attention with one."""

    def __init__(self, dim, context_dim=None, head_dim=32):
        super().__init__()
        if dim % head_dim != 0:
            raise ValueError("dim must be divisible by head_dim")
        if context_dim is None:
            context_dim = dim
        self.heads = dim // head_dim

        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(context_dim, dim, bias=False)
        self.to_v = nn.Linear(context_dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x, context=None, context_mask=None):
        """x: (B, N, dim), context: (B, M, context_dim), context_mask: (B, M) bool -> (B, N, dim).

        context_mask is True for tokens that may be attended to and False for padding.
        """
        if context is None:
            context = x

        q = rearrange(self.to_q(x), "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(self.to_k(context), "b m (h d) -> b h m d", h=self.heads)
        v = rearrange(self.to_v(context), "b m (h d) -> b h m d", h=self.heads)

        # softmax(q k^T / sqrt(head_dim)) v
        attn_mask = None if context_mask is None else context_mask[:, None, None, :]  # (B, 1, 1, M)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # (B, heads, N, head_dim)

        out = rearrange(out, "b h n d -> b n (h d)")        # (B, N, dim)
        return self.to_out(out)


class SpatialTransformer(nn.Module):
    """Self-attention, cross-attention to the text, then a feed-forward MLP."""

    def __init__(self, channels, context_dim=384, head_dim=32):
        super().__init__()

        # Entry
        self.norm_in = nn.GroupNorm(32, channels)
        self.proj_in = nn.Conv2d(channels, channels, kernel_size=1)

        # Self-attention: image tokens look at each other
        self.norm1 = nn.LayerNorm(channels)
        self.self_attention = Attention(channels, head_dim=head_dim)

        # Cross-attention: image tokens look at the caption
        self.norm2 = nn.LayerNorm(channels)
        self.cross_attention = Attention(channels, context_dim=context_dim, head_dim=head_dim)

        # Feed-forward MLP
        self.norm3 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

        # Exit, zero initialized: the transformer starts out returning its input
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x, context, context_mask=None):
        """x: (B, C, H, W), context: (B, 20, 384), context_mask: (B, 20) bool -> (B, C, H, W)."""
        height, width = x.shape[2:]

        h = self.proj_in(self.norm_in(x))
        tokens = rearrange(h, "b c h w -> b (h w) c")       # (B, H*W, C)

        tokens = tokens + self.self_attention(self.norm1(tokens))
        tokens = tokens + self.cross_attention(self.norm2(tokens), context, context_mask)
        tokens = tokens + self.mlp(self.norm3(tokens))

        h = rearrange(tokens, "b (h w) c -> b c h w", h=height, w=width)
        return x + self.proj_out(h)
