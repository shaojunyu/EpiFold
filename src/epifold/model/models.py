import torch
import torch.nn as nn
from collections import OrderedDict
from einops import rearrange
from .blocks import Conv2dTower, Conv1dTower, Conv2dBlock
import grelu.model.blocks
import numpy as np
from .layers import OneToTwo, ConcatDist2D, Symmetric2d
import torch.nn.functional as F


class DilatedConv1dBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        kernel_size,
        dilation: int = 1,
        order: str = "ACNDR",
        dropout: float = 0,
    ) -> None:
        super().__init__()
        self.conv_block1 = grelu.model.blocks.ConvBlock(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            order=order,
            norm=True,
            residual=False,
        )
        self.conv_block2 = grelu.model.blocks.ConvBlock(
            in_channels=hidden_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            dilation=1,
            order=order,
            norm=True,
            residual=False,
            dropout=dropout,
        )

    def forward(self, x):
        return torch.add(x, self.conv_block2(self.conv_block1(x)))


class DilatedConv2dBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        kernel_size,
        dilation: int = 1,
        order: str = "ACNDR",
        dropout: float = 0,
    ) -> None:
        super().__init__()
        self.conv_block1 = Conv2dBlock(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            order=order,
            norm=True,
            residual=False,
        )
        self.conv_block2 = Conv2dBlock(
            in_channels=hidden_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            dilation=1,
            order=order,
            norm=True,
            residual=False,
            dropout=dropout,
        )
        self.symmetric = Symmetric2d()

    def forward(self, x):
        x = torch.add(x, self.conv_block2(self.conv_block1(x)))
        return self.symmetric(x)


class AkitaModel(nn.Module):
    def __init__(self, n_tasks: int = 1) -> None:
        super(AkitaModel, self).__init__()
        self.n_tasks = n_tasks

        self.conv_block = grelu.model.blocks.ConvBlock(
            in_channels=4,
            out_channels=96,
            kernel_size=11,
            pool_func="max",
            pool_size=2,
            norm=True,
            residual=False,
            order="ACNDR",
        )

        conv_tower = [
            grelu.model.blocks.ConvBlock(
                in_channels=96,
                out_channels=96,
                kernel_size=5,
                pool_size=2,
                pool_func="max",
                norm=True,
                residual=False,
                order="ACNDR",
            )
            for i in range(10)
        ]
        self.conv_tower = nn.Sequential(
            OrderedDict(
                [(f"conv_block_{i}", block) for i, block in enumerate(conv_tower)]
            )
        )

        dilated_residual = []
        dilation = 1
        dilation_factor = 1.75
        for i in range(8):
            dilated_residual.append(
                DilatedConv1dBlock(
                    in_channels=96,
                    hidden_channels=48,
                    kernel_size=3,
                    dilation=int(np.round(dilation)),
                    order="ACNDR",
                    dropout=0.5,
                )
            )
            dilation *= dilation_factor
        self.dilated_residual = nn.Sequential(
            OrderedDict(
                [
                    (f"dilated_residual_{i}", block)
                    for i, block in enumerate(dilated_residual)
                ]
            )
        )
        self.conv_block2 = grelu.model.blocks.ConvBlock(
            in_channels=96,
            out_channels=64,
            kernel_size=5,
            dilation=1,
            order="ACNDR",
            norm=True,
            residual=False,
            dropout=0,
        )

        self.one_to_two = OneToTwo()
        self.concat_dist = ConcatDist2D()

        self.conv2d_block = Conv2dBlock(
            in_channels=65,
            out_channels=48,
            kernel_size=3,
            symmetric=True,
            norm=True,
            residual=False,
            order="ACNDR",
        )

        dilated_residual2 = []
        dilation = 1
        dilation_factor = 1.75
        for i in range(6):
            dilated_residual2.append(
                DilatedConv2dBlock(
                    in_channels=48,
                    hidden_channels=24,
                    kernel_size=3,
                    dilation=int(np.round(dilation)),
                    order="ACNDR",
                    dropout=0.5,
                )
            )
            dilation *= dilation_factor
        self.dilated_residual2 = nn.Sequential(
            OrderedDict(
                [
                    (f"dilated_residual2_{i}", block)
                    for i, block in enumerate(dilated_residual2)
                ]
            )
        )

        self.final = nn.Linear(48, self.n_tasks)

    def forward(self, x) -> torch.Tensor:
        """
        Forward pass of the Akita model.
        Args:
            x: Input tensor.
        Returns:
            Output tensor after processing through the model.
        """
        x = self.conv_block(x)
        x = self.conv_tower(x)
        x = self.dilated_residual(x)
        x = self.conv_block2(x)
        x = F.relu(x)
        x = self.one_to_two(x)
        x = self.concat_dist(x)
        x = self.conv2d_block(x)
        x = self.dilated_residual2(x)

        # x = self.m1(x)
        # x = self.m2(x)
        # x = self.m3(x)
        # # oned = x
        # batch_size, features, seq_len = x.shape
        # # Create copies of the input tensor for all positions
        # twod1 = x.repeat(1, seq_len, 1)
        # twod1 = twod1.view(batch_size, seq_len, seq_len, features)
        # # Transpose the second and third dimensions to get the j vectors
        # twod2 = twod1.permute(0, 2, 1, 3)

        # twod1 = twod1.unsqueeze(-1)
        # twod2 = twod2.unsqueeze(-1)
        # twod = torch.cat([twod1, twod2], dim=-1)
        # twod = torch.mean(twod, dim=-1)
        # twod = twod.permute(0, 3, 1, 2)  # (B, F, L, L)

        # x = self.m4(twod)
        # x = self.m5(x)
        # x = self.m6(x)

        # crop, # Assuming the model expects a crop of 32 on each side
        x = x[
            :,
            :,
            32:-32,
            32:-32,
        ]

        # get upper triangle
        idx = torch.triu_indices(x.shape[2], x.shape[3], offset=2)
        x = x[:, :, idx[0], idx[1]]

        # final
        x = self.final(x.transpose(1, 2))
        x = x.transpose(1, 2)

        return x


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
        self.rel_pos_dim = transformer_params.get("n_pos_features", 32) if rel_pos_dim is None else rel_pos_dim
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
            rel_pos_features = rel_pos_features.permute(2, 0, 1).unsqueeze(0).expand(B, -1, -1, -1)
            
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
