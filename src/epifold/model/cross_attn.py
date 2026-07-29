"""Lightweight cross-attention block for inter-chromosomal EpiFold.

Used between the per-region chunk embeddings (output of
``EpiFoldModel._encode_to_embeddings``) and the outer-concat pairwise
embedding. Lets each chromosome's chunk embeddings attend to the *other*
chromosome's chunk embeddings so cross-chromosome context is built before
the 2D decoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention block with residual connections.

    Forward::
        y = src + MHA(LN(src), K=LN(ctx), V=LN(ctx))
        y = y  + FFN(LN(y))

    The same module can be applied symmetrically in both directions to
    update ``emb1`` with context from ``emb2`` and vice versa.

    Args:
        d_model: token embedding dimension.
        n_heads: number of attention heads.
        ff_dim: hidden width of the feed-forward network. Defaults to
            ``4 * d_model``.
        dropout: attention + residual dropout.
        ff_dropout: FFN dropout.
    """

    def __init__(
        self,
        d_model: int = 96,
        n_heads: int = 8,
        ff_dim: int | None = None,
        dropout: float = 0.05,
        ff_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        ff_dim = ff_dim or 4 * d_model

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.norm_ff = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(ff_dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(ff_dropout),
        )

    def forward(
        self, src: torch.Tensor, ctx: torch.Tensor
    ) -> torch.Tensor:
        """Apply cross-attention from ``ctx`` to ``src``.

        Args:
            src: ``(B, N_src, D)`` query stream.
            ctx: ``(B, N_ctx, D)`` key/value stream.

        Returns:
            ``(B, N_src, D)`` updated src embeddings.
        """
        B, N_src, D = src.shape
        N_ctx = ctx.shape[1]

        q = self.q_proj(self.norm_q(src))
        k = self.k_proj(self.norm_kv(ctx))
        v = self.v_proj(self.norm_kv(ctx))

        # (B, H, N, head_dim)
        q = q.view(B, N_src, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N_ctx, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N_ctx, self.n_heads, self.head_dim).transpose(1, 2)

        # scaled dot-product attention; setattr needed?
        cam = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        cam = cam.transpose(1, 2).contiguous().view(B, N_src, D)
        cam = self.out_proj(cam)
        src = src + self.dropout(cam)

        # FFN
        src = src + self.ff(self.norm_ff(src))
        return src


class CrossAttentionTower(nn.Module):
    """Stack of :class:`CrossAttentionBlock` with symmetric bidirectional update.

    Forward updates ``emb1`` and ``emb2`` simultaneously such that, at
    each block, ``emb1`` attends to ``emb2`` and ``emb2`` attends to
    ``emb1`` (using the *pre-update* values for both directions to keep
    symmetry).
    """

    def __init__(
        self,
        n_blocks: int = 2,
        d_model: int = 96,
        n_heads: int = 8,
        ff_dim: int | None = None,
        dropout: float = 0.05,
        ff_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ff_dim=ff_dim,
                    dropout=dropout,
                    ff_dropout=ff_dropout,
                )
                for _ in range(n_blocks)
            ]
        )

    def forward(
        self, emb1: torch.Tensor, emb2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for blk in self.blocks:
            new1 = blk(emb1, emb2)
            new2 = blk(emb2, emb1)
            emb1, emb2 = new1, new2
        return emb1, emb2