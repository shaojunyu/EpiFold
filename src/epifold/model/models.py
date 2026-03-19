import torch
import torch.nn as nn
from collections import OrderedDict
from einops import rearrange
from .blocks import (
    Conv2dTower,
    Conv1dTower,
    SkipProjection,
    AttentionPool1d,
)
from grelu.model.layers import Activation
import grelu.model.blocks
from .layers import Symmetric2d
from typing import Optional, List
import torch.nn.functional as F


class EpiFoldModel(nn.Module):
    """
    EpiFold model
    Args:
        input_seq_len: length of the input sequence, default is 4Mb
        input_channels: number of input channels, default is 4 for ATCG
        chunk_size: size of the chunk
        embedding_dim: size of the embedding for each chunk
        encoder_params: parameters for the encoder, passed to grelu.model.blocks.ConvTower
        transformer_params: parameters for the transformer, passed to grelu.model.blocks.TransformerTower
        decoder_params: parameters for the decoder, passed to epifold.blocks.Conv2dTower
        unet_params: parameters for UNet-style skip connections. Encoder intermediate
            features are fused with the transformer output at the 1D chunk-embedding
            level (before pairwise 2D conversion).
            skip_layers: which encoder blocks to capture. Supports negative
                indexing (e.g. [-1, -3] = last and third-from-last block).
            skip_act_func: activation for fusion (default: 'gelu')
    """

    def __init__(
        self,
        input_seq_len: int = 4_000_000,  # length of the input sequence, default is 4Mb
        input_channels: int = 4,  # number of input channels, default is 4 for ATCG
        # chunk parameters
        chunk_size: int = 5_000,  # size of the chunk
        overlap_size: int = 0,  # overlap size (bp) on each side of the chunk for encoder context
        embedding_dim: int = 64,  # size of the embedding for each chunk
        target_crop_size: int = 0,
        n_tasks: int = 1,  # number of tasks, default is 1
        diagonal_offset: int = 0,  # offset for the diagonal, used to ignore the first n diagonals.
        use_symmetric2d: bool = True,  # whether to use symmetric2d layer
        rel_pos_dim: int = None,  # dim of rel pos embeddings. Defaults to transformer_params['n_pos_features']
        max_rel_dist: int = 2000,  # maximum relative distance for embeddings
        num_1d_features: int = 0,  # number of auxiliary 1D targets
        encoder_params: dict = {
            "n_blocks": 11,
            "stem_kernel_size": 15,
            "stem_channels": 96,
            "channel_init": 64,
            "kernel_size": 5,
            "norm": True,
            "pool_func": "max",
            "pool_size": 2,
            "residual": True,
            "act_func": "gelu",
            "order": "ACNDR",
        },
        transformer_params: dict = {
            "n_blocks": 4,
            "n_heads": 8,
            "n_pos_features": 32,
            "key_len": 64,
            "value_len": 64,
            "pos_dropout": 0.01,
            "attn_dropout": 0.05,
            "ff_dropout": 0.05,
        },
        decoder_params: dict = {
            "n_blocks": 7,
            "stem_channels": 128,
            "stem_kernel_size": 3,
            "channel_init": 64,
            "kernel_size": 3,
            "dilation_mult": 2,
            "dilation_cycle": None,
            "norm": True,
            "residual": True,
            "act_func": "gelu",
            "order": "ACNDR",
        },
        unet_params: Optional[dict] = None,
    ) -> None:
        super(EpiFoldModel, self).__init__()
        self.input_seq_len = input_seq_len
        self.input_channels = input_channels
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.embedding_dim = embedding_dim
        self.target_crop_size = target_crop_size
        self.n_tasks = n_tasks
        self.diagonal_offset = diagonal_offset
        self.use_symmetric2d = use_symmetric2d
        self.num_1d_features = num_1d_features

        # UNet skip connections (Borzoi-inspired)
        # Copy dicts to avoid mutating default arguments
        encoder_params = dict(encoder_params)
        transformer_params = dict(transformer_params)
        decoder_params = dict(decoder_params)

        self.unet_enabled = (
            unet_params is not None and len(unet_params.get("skip_layers", [])) > 0
        )
        if self.unet_enabled:
            encoder_params["skip_layers"] = unet_params["skip_layers"]

        # The encoder processes chunks of size chunk_size + 2*overlap_size.
        # The full encoder output (including overlap tokens) is flattened and
        # projected to embedding_dim by the proj layer.
        encoder_chunk_size = chunk_size + 2 * overlap_size

        encoder_params["in_channels"] = input_channels
        encoder_params["input_seq_len"] = encoder_chunk_size
        self.seq_encoder = Conv1dTower(**encoder_params)

        # UNet skip projections for 1D fusion (transformer output level)
        if self.unet_enabled:
            skip_channels = self.seq_encoder.get_skip_channels()
            self.skip_projections = nn.ModuleList(
                [SkipProjection(ch, embedding_dim) for ch in skip_channels]
            )
            self._skip_act_func = unet_params.get("skip_act_func", "gelu")

        # Chunk embedding projection
        self.encoder_out_channels = self.seq_encoder.out_channels
        if self.unet_enabled:
            # UNet mode: attention pooling + linear projection
            self.pool = AttentionPool1d(self.encoder_out_channels)
            if self.encoder_out_channels != embedding_dim:
                self.proj = nn.Linear(self.encoder_out_channels, embedding_dim)
            else:
                self.proj = nn.Identity()
        else:
            # Default (Mar17): flatten encoder output + linear projection
            encoder_output_seq_len = self.seq_encoder.output_seq_len
            encoder_flat_dim = self.encoder_out_channels * encoder_output_seq_len
            self.proj = nn.Linear(encoder_flat_dim, embedding_dim)

        transformer_params["in_channels"] = embedding_dim
        self.transformer_tower = grelu.model.blocks.TransformerTower(
            **transformer_params
        )

        # symmetric 2d layer is applied in forward before and after
        if use_symmetric2d:
            self.symmetric2d = Symmetric2d()
        else:
            self.symmetric2d = nn.Identity()

        # Add relative positional encoding
        self.rel_pos_dim = (
            transformer_params.get("n_pos_features", 32)
            if rel_pos_dim is None
            else rel_pos_dim
        )
        self.max_rel_dist = max_rel_dist
        if self.rel_pos_dim > 0:
            self.rel_pos_emb = nn.Embedding(self.max_rel_dist, self.rel_pos_dim)

        # UNet fusion layer: fuse skip features with transformer output
        if self.unet_enabled:
            self.skip_fusion_norm = nn.LayerNorm(embedding_dim)
            self.skip_fusion_act = Activation(self._skip_act_func)

        # decoder
        decoder_params["in_channels"] = embedding_dim * 2 + self.rel_pos_dim
        if self.unet_enabled:
            # UNet mode: separate tower + complex head (with optional decoder skips)
            self.decoder_tower = Conv2dTower(**decoder_params)
            self.decoder_skip_enabled = len(self.decoder_tower.skip_layers) > 0
            if self.decoder_skip_enabled:
                skip_2d_channels = self.decoder_tower.get_skip_channels()
                head_in = self.decoder_tower.out_channels + sum(skip_2d_channels)
            else:
                head_in = self.decoder_tower.out_channels
            head_mid = head_in // 2
            self.decoder_head = nn.Sequential(
                nn.Conv2d(head_in, head_mid, kernel_size=1),
                nn.BatchNorm2d(head_mid),
                Activation("gelu"),
                nn.Conv2d(head_mid, n_tasks, kernel_size=1),
            )
        else:
            # Default (Mar17): Sequential(tower, head) with simple Conv2d head
            decoder_tower = Conv2dTower(**decoder_params)
            self.decoder = nn.Sequential(
                OrderedDict(
                    [
                        ("tower", decoder_tower),
                        (
                            "head",
                            nn.Conv2d(
                                decoder_tower.out_channels, n_tasks, kernel_size=1
                            ),
                        ),
                    ]
                )
            )

        if self.num_1d_features > 0:
            self.head_1d = nn.Sequential(
                nn.Conv1d(embedding_dim, embedding_dim, kernel_size=1),
                nn.BatchNorm1d(embedding_dim),
                Activation("gelu"),
                nn.Conv1d(embedding_dim, self.num_1d_features, kernel_size=1),
                nn.Sigmoid(),
            )

    def forward(self, x) -> torch.Tensor:
        batch_size, _, length = x.shape  # (B, C, L)
        if length % self.chunk_size != 0:
            raise ValueError(
                f"Input length {length} is not divisible by chunk size {self.chunk_size}"
            )

        n_chunks = length // self.chunk_size

        # 1. split input sequence into chunks (with optional overlap)
        if self.overlap_size > 0:
            # Pad both ends with reflect padding to provide overlap context
            x = F.pad(x, (self.overlap_size, self.overlap_size), mode="reflect")
            # Use unfold to extract overlapping windows
            # window size = chunk_size + 2 * overlap_size, stride = chunk_size
            window_size = self.chunk_size + 2 * self.overlap_size
            # x: (B, C, L+2*overlap) -> unfold -> (B, C, n_chunks, window_size)
            x = x.unfold(dimension=2, size=window_size, step=self.chunk_size)
            # -> (B*n_chunks, C, window_size)
            x = rearrange(x, "b c n w -> (b n) c w")
        else:
            x = rearrange(
                x,
                "batch_size channels (n_chunk chunk_size) -> (batch_size n_chunk) channels chunk_size",
                chunk_size=self.chunk_size,
            )

        # 2. encode sequence chunks (with optional skip features for UNet)
        if self.unet_enabled:
            x, skip_features = self.seq_encoder(x)
        else:
            x = self.seq_encoder(x)

        # 3. pool/flatten + project to embedding dim
        if self.unet_enabled:
            x = self.pool(x)  # (B*n_chunks, out_channels)
        else:
            x = x.flatten(1)  # (B*n_chunks, out_channels * seq_len)
        x = x.view(batch_size, n_chunks, -1)  # (B, n_chunks, D)
        x = self.proj(x)  # (B, n_chunks, embedding_dim)

        # 4. transformer tower
        x = rearrange(
            x, "batch_size n_chunk embedding_dim -> batch_size embedding_dim n_chunk"
        )
        x = self.transformer_tower(x)  # (B, embedding_dim, n_chunk)

        # 4.5 UNet fusion: add encoder skip features to transformer output
        if self.unet_enabled:
            for proj, skip_feat in zip(self.skip_projections, skip_features):
                x = x + proj(skip_feat, batch_size, n_chunks)
            # LayerNorm over embedding dim (permute to n_chunk last for LN)
            x = x.permute(0, 2, 1)  # (B, n_chunk, embedding_dim)
            x = self.skip_fusion_norm(x)
            x = x.permute(0, 2, 1)  # (B, embedding_dim, n_chunk)
            x = self.skip_fusion_act(x)

        # Output 1D aux target predictions if enabled
        pred_1d = None
        if self.num_1d_features > 0:
            pred_1d = self.head_1d(x)

        # 5. generate feature pair embeddings, Optimized for GPU
        # Input: (batch, channels, length)
        B, C, L = x.shape
        # Create x_i (broadcast along rows): (batch, channels, length, 1) -> (batch, channels, length, length)
        x_i = x.reshape(B, C, L, 1).expand(B, C, L, L)
        # Create x_j (broadcast along columns): (batch, channels, 1, length) -> (batch, channels, length, length)
        x_j = x.reshape(B, C, 1, L).expand(B, C, L, L)

        # Add relative positional embeddings if enabled
        if self.rel_pos_dim > 0:
            pos = torch.arange(L, device=x.device)
            # Calculate absolute relative distance
            rel_dist = torch.abs(pos.unsqueeze(0) - pos.unsqueeze(1))
            # Clamp to max_rel_dist - 1
            rel_dist = torch.clamp(rel_dist, max=self.max_rel_dist - 1)

            # Get embeddings: (L, L, rel_pos_dim)
            rel_pos_features = self.rel_pos_emb(rel_dist)
            # Shape to (batch, rel_pos_dim, L, L)
            rel_pos_features = (
                rel_pos_features.permute(2, 0, 1).unsqueeze(0).expand(B, -1, -1, -1)
            )

            # Concatenate x_i, x_j, and rel_pos_features along channel dim
            x = torch.cat([x_i, x_j, rel_pos_features], dim=1)
        else:
            # Concatenate x_i and x_j: (batch, channels, length, length) -> (batch, channels*2, length, length)
            x = torch.cat([x_i, x_j], dim=1)

        # 6. Symmetric2d -> decoder -> Symmetric2d
        x = self.symmetric2d(x)
        if self.unet_enabled:
            if self.decoder_skip_enabled:
                x, decoder_skips = self.decoder_tower(x)
                x = torch.cat([x] + decoder_skips, dim=1)
            else:
                x = self.decoder_tower(x)
            x = self.decoder_head(x)
        else:
            x = self.decoder(x)  # Mar17: Sequential(tower, head)
        x = self.symmetric2d(x)

        # crop output
        if self.target_crop_size > 0:
            x = x[
                :,
                :,
                self.target_crop_size : -self.target_crop_size,
                self.target_crop_size : -self.target_crop_size,
            ]

        if pred_1d is not None:
            return x, pred_1d
        return x
