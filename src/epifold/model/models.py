import torch
import torch.nn as nn
from einops import rearrange
from .blocks import Conv2dTower
import grelu.model.blocks


class EpiFoldModel(nn.Module):
    def __init__(
        self,
        seq_len: int = 2_000_000,  # length of the input sequence
        chunk_size: int = 5_000,  # size of the chunk
        embedding_dim: int = 256,  # size of the embedding for each chunk
    ):
        super(EpiFoldModel, self).__init__()
        self.seq_len = seq_len
        self.chunk_size = chunk_size
        self.embedding_dim = embedding_dim
        # encoder
        self.seq_encoder = grelu.model.blocks.ConvTower(
            stem_channels=64,
            stem_kernel_size=15,
            n_blocks=9,
            channel_init=64,
            channel_mult=1.2,
            kernel_size=5,
            norm=True,
            pool_func="attn",
            pool_size=2,
            residual=True,
        )
        # generate a test input to check the output shape
        x = torch.randn(1, 4, chunk_size)
        x = self.seq_encoder(x)
        print(f"Output shape of SeqEncoder: {x.shape}")
        self.fc1 = nn.Linear(
            x.shape[1] * x.shape[2],
            embedding_dim,
        )
        # delete the test input
        del x

        # self.SeqEncoder = nn.Sequential(
        #     seq_encoder,
        #     # fc1,
        # )

        self.transformer_tower = grelu.model.blocks.TransformerTower(
            in_channels=embedding_dim,
            n_blocks=9,
            n_heads=8,
            n_pos_features=64,
            # flash_attn=True,
        )

        # decoder
        decoder_tower = Conv2dTower(
            in_channels=512,
            stem_channels=256,
            channel_init=256,
            n_blocks=9,
            dilation_mult=2,
        )
        decoder_head = nn.Conv2d(decoder_tower.out_channels, 1, kernel_size=1)
        self.decoder = nn.Sequential(decoder_tower, decoder_head)

    def forward(self, x):
        batch_size, _, length = x.shape  # (B, C, L)
        if length % self.chunk_size != 0:
            raise ValueError(
                f"Input length {length} is not divisible by chunk size {self.chunk_size}"
            )
        n_chunks = length // self.chunk_size
        print(n_chunks)
        x = rearrange(
            x,
            "batch_size channels (n_chunk chunk_size) -> (batch_size n_chunk) channels chunk_size",
            chunk_size=self.chunk_size,
        )

        x = self.seq_encoder(x)
        print(x.shape)
        x = rearrange(
            x,
            "(batch_size n_chunk) channels new_seq_len -> batch_size n_chunk (channels new_seq_len)",
            batch_size=batch_size,
            channels=self.seq_encoder.out_channels,
        )
        x = self.fc1(x)
        x = rearrange(
            x, "batch_size n_chunk embedding_dim -> batch_size embedding_dim n_chunk"
        )
        x = self.transformer_tower(x)  # (B, embedding_dim, n_chunk)

        # generate feature pair embeddings
        # X (B, embedding_dim, n_chunk) -> (B, embedding_dim * 2, n_chunk, n_chunk)
        # Generate feature pairs
        x = x.permute(0, 2, 1)  # (batch_size, n_chunk, embedding_dim)
        x_i = x.unsqueeze(2)  # (batch_size, n_chunk, 1, embedding_dim)
        x_j = x.unsqueeze(1)  # (batch_size, 1, n_chunk, embedding_dim)

        # Concatenate feature pairs
        x = torch.cat(
            [
                x_i.expand(-1, -1, x.shape[1], -1),
                x_j.expand(-1, x.shape[1], -1, -1),
            ],
            dim=-1,
        )  # (batch_size, n_chunk, n_chunk, embedding_dim*2)

        # covert to channels first
        x = x.permute(0, 3, 1, 2)  # (batch_size, channels*2, n_chunk, n_chunk)

        # decode
        x = self.decoder(x)
        return x
