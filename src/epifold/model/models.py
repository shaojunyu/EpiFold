import torch
import torch.nn as nn
from collections import OrderedDict
from einops import rearrange
from .blocks import Conv2dTower, Conv1dTower
import grelu.model.blocks
from .layers import Symmetric2d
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
    """

    def __init__(
        self,
        input_seq_len: int = 4_000_000,  # length of the input sequence, default is 4Mb
        input_channels: int = 4,  # number of input channels, default is 4 for ATCG
        # chunk parameters
        chunk_size: int = 5_000,  # size of the chunk
        overlap_size: int = 0,  # overlap size (bp) on each side of the chunk for encoder context
        embedding_dim: int = 256,  # size of the embedding for each chunk
        target_crop_size: int = 0,
        n_tasks: int = 1,  # number of tasks, default is 1
        diagonal_offset: int = 0,  # offset for the diagonal, used to ignore the first n diagonals.
        use_symmetric2d: bool = True,  # whether to use symmetric2d layer
        rel_pos_dim: int = None,  # dim of rel pos embeddings. Defaults to transformer_params['n_pos_features']
        max_rel_dist: int = 2000,  # maximum relative distance for embeddings
        encoder_params: dict = {
            "n_blocks": 9,
            "stem_kernel_size": 15,
            "stem_channels": 64,
            "channel_init": 64,
            "kernel_size": 5,
            "norm": True,
            "pool_func": "attn",
            "pool_size": 2,
            "residual": True,
        },
        transformer_params: dict = {
            "n_blocks": 1,
            "n_heads": 8,
            "n_pos_features": 32,
            "key_len": 64,
            "value_len": 64,
            "pos_dropout": 0.01,
            "attn_dropout": 0.05,
            "ff_dropout": 0.05,
        },
        decoder_params: dict = {
            "n_blocks": 6,
            "stem_channels": 128,
            "channel_init": 128,
            "dilation_mult": 1,
            "dilation_cycle": None,
            "norm": True,
            "residual": True,
            "dropout": 0.05,
            "order": "CNDRA",
        },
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

        # The encoder processes chunks of size chunk_size + 2*overlap_size.
        # The full encoder output (including overlap tokens) is flattened and
        # projected to embedding_dim by the proj layer.
        encoder_chunk_size = chunk_size + 2 * overlap_size

        encoder_params["in_channels"] = input_channels
        encoder_params["input_seq_len"] = encoder_chunk_size
        self.seq_encoder = Conv1dTower(**encoder_params)

        self.encoder_output_seq_len = (
            self.seq_encoder.output_seq_len * self.seq_encoder.out_channels
        )
        before_proj_dim = (
            self.seq_encoder.output_seq_len * self.seq_encoder.out_channels
        )
        if before_proj_dim != embedding_dim:
            self.proj = nn.Linear(
                in_features=before_proj_dim,
                out_features=embedding_dim,
            )
        else:
            self.proj = nn.Identity()

        # self.proj = nn.AdaptiveMaxPool1d(output_size=embedding_dim)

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

        # decoder
        decoder_params["in_channels"] = embedding_dim * 2 + self.rel_pos_dim
        decoder_tower = Conv2dTower(**decoder_params)
        decoder_head = nn.Conv2d(decoder_tower.out_channels, n_tasks, kernel_size=1)
        self.decoder = nn.Sequential(
            OrderedDict([("tower", decoder_tower), ("head", decoder_head)])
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

        # 2. encode sequence chunks
        x = self.seq_encoder(x)

        # 3. flatten and project to embedding dim
        x = rearrange(
            x,
            "(batch_size n_chunk) channels new_seq_len -> batch_size n_chunk (channels new_seq_len)",
            batch_size=batch_size,
            channels=self.seq_encoder.out_channels,
        )
        x = self.proj(x)

        # 4. transformer tower
        x = rearrange(
            x, "batch_size n_chunk embedding_dim -> batch_size embedding_dim n_chunk"
        )
        x = self.transformer_tower(x)  # (B, embedding_dim, n_chunk)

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
        x = self.decoder(x)  # (batch, n_tasks, length, length)
        x = self.symmetric2d(x)

        # crop output
        if self.target_crop_size > 0:
            x = x[
                :,
                :,
                self.target_crop_size : -self.target_crop_size,
                self.target_crop_size : -self.target_crop_size,
            ]

        return x
