import torch
import torch.nn as nn
from einops import rearrange
from .blocks import Conv2dTower, Conv1dTower
import grelu.model.blocks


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
        encoder_params: dict = {"stem_kernel_size": 15, "stem_channels": 64},
        transformer_params: dict = {},
        decoder_params: dict = {},
    ):
        super(EpiFoldModel, self).__init__()
        self.input_seq_len = input_seq_len
        self.input_channels = input_channels
        self.chunk_size = chunk_size
        self.embedding_dim = embedding_dim

        encoder_params["in_channels"] = input_channels
        encoder_params["input_seq_len"] = chunk_size
        self.seq_encoder = Conv1dTower(**encoder_params)

        self.fc1 = nn.Linear(
            in_features=self.seq_encoder.output_seq_len * self.seq_encoder.out_channels,
            out_features=embedding_dim,
        )

        transformer_params["in_channels"] = embedding_dim
        self.transformer_tower = grelu.model.blocks.TransformerTower(
            **transformer_params
        )

        # decoder
        decoder_params["in_channels"] = embedding_dim * 2
        decoder_tower = Conv2dTower(**decoder_params)
        decoder_head = nn.Conv2d(decoder_tower.out_channels, 1, kernel_size=1)
        self.decoder = nn.Sequential(decoder_tower, decoder_head)

    def forward(self, x):
        batch_size, _, length = x.shape  # (B, C, L)
        if length % self.chunk_size != 0:
            raise ValueError(
                f"Input length {length} is not divisible by chunk size {self.chunk_size}"
            )
        n_chunks = length // self.chunk_size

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
        x = self.fc1(x)

        # 4. transformer tower
        x = rearrange(
            x, "batch_size n_chunk embedding_dim -> batch_size embedding_dim n_chunk"
        )
        x = self.transformer_tower(x)  # (B, embedding_dim, n_chunk)

        # 5. generate feature pair embeddings
        # X (B, embedding_dim, n_chunk) -> (B, embedding_dim * 2, n_chunk, n_chunk)
        # Generate feature pairs
        x = x.permute(0, 2, 1)  # (batch_size, n_chunk, embedding_dim)
        
        # x = torch.cat([torch.einsum("bik,bjk->bijk", x, x)], dim=-1)
        # print(x.shape)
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

        # 6. decode
        x = self.decoder(x).squeeze(1)
        return x
