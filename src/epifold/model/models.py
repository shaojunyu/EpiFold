import torch
import torch.nn as nn
from collections import OrderedDict
from einops import rearrange
from .blocks import Conv2dTower, Conv1dTower, Conv2dBlock
import grelu.model.blocks


class AkitaModel(nn.Module):
    """
    Akita model
    Args:
    """

    def __init__(self) -> None:
        super(AkitaModel, self).__init__()
        self.m1 = Conv1dTower(
            in_channels=4,
            input_seq_len=1_048_576,
            n_blocks=12,
            stem_kernel_size=11,
            stem_channels=96,
            channel_init=96,
            kernel_size=5,
            norm=True,
            pool_func="max",
            pool_size=2,
            residual=False,
            order="ACNDR",
        )
        self.m2 = Conv1dTower(
            in_channels=96,
            input_seq_len=1024,
            stem_channels=48,
            stem_kernel_size=3,
            channel_init=48,
            kernel_size=3,
            dilation_mult=1.75,
            n_blocks=8,
            norm=True,
            residual=True,
            order="ACNDR",
        )
        self.m3 = grelu.model.blocks.ConvBlock(
            in_channels=48,
            out_channels=64,
            kernel_size=3,
            norm=True,
            residual=False,
            order="ACNDR",
        )

        self.m4 = Conv2dBlock(in_channels=64, out_channels=48, kernel_size=3)
        self.m5 = Conv2dTower(
            in_channels=48,
            stem_channels=48,
            stem_kernel_size=3,
            channel_init=48,
            n_blocks=6,
            kernel_size=3,
            dilation_mult=1.75,
            order="ACNDR",
            residual=True,
            norm=True,
            dropout=0.1,
        )
        self.m6 = Conv2dBlock(
            in_channels=48,
            out_channels=1,
            kernel_size=1,
        )

    def forward(self, x) -> torch.Tensor:
        """
        Forward pass of the Akita model.
        Args:
            x: Input tensor.
        Returns:
            Output tensor after processing through the model.
        """
        x = self.m1(x)
        x = self.m2(x)
        x = self.m3(x)
        # oned = x
        batch_size, features, seq_len = x.shape
        # Create copies of the input tensor for all positions
        twod1 = x.repeat(1, seq_len, 1)
        twod1 = twod1.view(batch_size, seq_len, seq_len, features)
        # Transpose the second and third dimensions to get the j vectors
        twod2 = twod1.permute(0, 2, 1, 3)

        twod1 = twod1.unsqueeze(-1)
        twod2 = twod2.unsqueeze(-1)
        twod = torch.cat([twod1, twod2], dim=-1)
        twod = torch.mean(twod, dim=-1)
        twod = twod.permute(0, 3, 1, 2)  # (B, F, L, L)

        x = self.m4(twod)
        x = self.m5(x)
        x = self.m6(x)

        # crop
        x = x.squeeze(1)  # (B, L, L)
        x = x[
            :,
            16:-16,
            16:-16,
        ]  # Assuming the model expects a crop of 16 on each side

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
        embedding_dim: int = 256,  # size of the embedding for each chunk
        target_crop_size: int = 0,
        n_tasks: int = 1,  # number of tasks, default is 1
        diagonal_offset: int = 0,  # offset for the diagonal, used to ignore the first n diagonals.
        output_shape: str = "square",  # output shape, square or upper_tri 1D vector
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
        self.embedding_dim = embedding_dim
        self.target_crop_size = target_crop_size
        self.n_tasks = n_tasks
        self.output_shape = output_shape
        self.diagonal_offset = diagonal_offset

        encoder_params["in_channels"] = input_channels
        encoder_params["input_seq_len"] = chunk_size
        self.seq_encoder = Conv1dTower(**encoder_params)

        # self.proj = nn.Sequential(
        #     nn.Linear(
        #         in_features=self.seq_encoder.output_seq_len
        #         * self.seq_encoder.out_channels,
        #         out_features=512,
        #     ),
        #     nn.ReLU(),
        #     nn.Linear(
        #         in_features=512,
        #         out_features=embedding_dim,
        #     ),
        #     # nn.ReLU(),
        # )
        self.encoder_output_seq_len = (
            self.seq_encoder.output_seq_len * self.seq_encoder.out_channels
        )
        self.proj = nn.Linear(
            in_features=self.seq_encoder.output_seq_len * self.seq_encoder.out_channels,
            out_features=embedding_dim,
        )

        # self.proj = nn.AdaptiveMaxPool1d(output_size=embedding_dim)

        transformer_params["in_channels"] = embedding_dim
        self.transformer_tower = grelu.model.blocks.TransformerTower(
            **transformer_params
        )

        # decoder
        decoder_params["in_channels"] = embedding_dim * 2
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

        # 1. split input sequence into chunks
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
        # Concatenate x_i and x_j: (batch, channels, length, length) -> (batch, channels*2, length, length)
        x = torch.cat([x_i, x_j], dim=1)

        # 6. decode
        x = self.decoder(x)  # (batch, n_tasks, length, length)

        # crop output
        if self.target_crop_size > 0:
            x = x[
                :,
                :,
                self.target_crop_size : -self.target_crop_size,
                self.target_crop_size : -self.target_crop_size,
            ]

        # reshape output based on target_shape
        if self.output_shape == "upper_tri":
            idx = torch.triu_indices(
                x.shape[2], x.shape[3], offset=self.diagonal_offset
            )
            x = x[:, :, idx[0], idx[1]]

        return x
