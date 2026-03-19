import grelu.model
import grelu.model.blocks
import torch
from torch import nn, Tensor
from typing import Optional, Union, List, cast
import grelu
from grelu.model.layers import Activation, Dropout
from .layers import Symmetric2d
# TODO: Add docstrings

Conv1DBlock = grelu.model.blocks.ConvBlock


class AttentionPool1d(nn.Module):
    """Attention-weighted pooling over the sequence dimension.

    Learns position-specific attention weights to produce a weighted
    average of features across sequence positions.

    Input: (B, C, L) -> Output: (B, C)
    """

    def __init__(self, in_channels: int):
        super().__init__()
        self.attention = nn.Linear(in_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        x_t = x.permute(0, 2, 1)  # (B, L, C)
        attn_weights = torch.softmax(self.attention(x_t), dim=1)  # (B, L, 1)
        return (x_t * attn_weights).sum(dim=1)  # (B, C)


class Conv1dTower(grelu.model.blocks.ConvTower):
    """1D Convolutional tower. Adapted from relu.model.blocks.ConvTower with enhancements:
    - support for different input channels
    - support for calculating output sequence length
    - support for returning low-level skip features (UNet-style)
    """

    def __init__(
        self,
        in_channels: int = 4,
        input_seq_len: Optional[int] = None,
        padding: Union[int, str] = "same",
        skip_layers: Optional[List[int]] = None,
        **kwargs,
    ):
        """
        Args:
            input_seq_len: length of the input sequence
            in_channels: number of input channels
            skip_layers: indices of encoder blocks whose outputs are returned
                as low-level skip features for UNet-style fusion.
                Supports negative indexing (e.g. -1 = last block, -3 = third from last).
            **kwargs: additional arguments to pass to grelu.model.blocks.ConvTower:
                n_blocks: Number of convolutional blocks, including the stem
                stem_channels: Number of channels in the stem,
                stem_kernel_size: Kernel width for the stem
                kernel_size: Convolutional kernel width
                channel_init: Initial number of channels,
                channel_mult: Factor by which to multiply the number of channels in each block
                dilation_init: Initial dilation
                dilation_mult: Factor by which to multiply the dilation in each block
                act_func: Name of the activation function
                pool_func: Name of the pooling function
                pool_size: Width of the pooling layers
                dropout: Dropout probability
                norm: If True, apply batch norm
                residual: If True, apply residual connection
                order: A string representing the order in which operations are
                    to be performed on the input. For example, "CDNRA" means that the
                    operations will be performed in the order: convolution, dropout,
                    batch norm, residual addition, activation. Pooling is not included
                    as it is always performed last.
                crop_len: Number of positions to crop at either end of the output
                dtype: Data type of the weights
                device: Device on which to store
        """
        super().__init__(**kwargs)
        self.input_seq_len = input_seq_len
        self.in_channels = in_channels
        # Resolve negative indices to positive and sort to match forward iteration order
        n_blocks = len(self.blocks)
        self.skip_layers = sorted([idx % n_blocks for idx in (skip_layers or [])])
        self._skip_set = set(self.skip_layers)

        # Enable return_pre_pool on skip-layer blocks so we capture
        # higher-resolution features before pooling for UNet fusion.
        for idx in self.skip_layers:
            block = self.blocks[idx]
            if hasattr(block, "return_pre_pool"):
                object.__setattr__(block, "return_pre_pool", True)

        # Change the input channels of the model to include the epigenomic signals
        if self.in_channels > 4:
            old_layer = cast(nn.Conv1d, self.blocks[0].conv)
            new_layer = torch.nn.Conv1d(
                in_channels=in_channels,
                out_channels=old_layer.out_channels,
                kernel_size=old_layer.kernel_size[0],
                stride=old_layer.stride[0],
                padding=old_layer.padding[0]
                if isinstance(old_layer.padding, tuple)
                else old_layer.padding,
                dilation=old_layer.dilation[0],
                bias=old_layer.bias is not None,
            )
            # transfer the weights from the old conv layer to the new conv layer
            # only transfer the weights for the first 4 channels
            new_weight = torch.nn.Parameter(
                torch.cat(
                    [
                        old_layer.weight,
                        new_layer.weight[:, 4:, :],
                    ],
                    dim=1,
                )
            )
            self.blocks[0].conv = new_layer
            self.blocks[0].conv.weight = new_weight

        # update the padding
        for block in self.blocks:
            conv = cast(nn.Conv1d, block.conv)
            conv.padding = padding  # type: ignore[assignment]

    def forward(self, x: Tensor) -> Union[Tensor, tuple]:
        """Forward pass. Returns (output, skip_features) if skip_layers is set.

        Skip features are captured *before* pooling (via return_pre_pool)
        to preserve higher spatial resolution for UNet-style fusion.
        """
        skips = []
        for i, block in enumerate(self.blocks):
            out = block(x)
            if i in self._skip_set:
                # ConvBlock with return_pre_pool=True returns (pooled, pre_pool)
                if isinstance(out, tuple):
                    x, pre_pool = out
                    skips.append(pre_pool)
                else:
                    # Stem or blocks without pooling — use output directly
                    x = out
                    skips.append(out)
            else:
                x = out
        if self.skip_layers:
            return x, skips
        return x

    def get_skip_channels(self) -> List[int]:
        """Return the output channels at each skip layer."""
        return [
            cast(nn.Conv1d, self.blocks[i].conv).out_channels for i in self.skip_layers
        ]

    @property
    def output_seq_len(self) -> int:
        """
        Calculate the output sequence length
        """
        if self.input_seq_len is None:
            raise ValueError(
                "input_seq_len must be specified to calculate output_seq_len"
            )
        # Save training state and switch to eval mode to avoid BatchNorm issues with batch_size=1
        was_training = self.training
        self.eval()
        # generate a dummy input to calculate the output sequence length
        with torch.no_grad():
            dummy_input = torch.randn(1, self.in_channels, self.input_seq_len)
            output = self(dummy_input)
            if isinstance(output, tuple):
                output = output[0]
            output_seq_len = output.shape[-1]
        # Restore training state
        if was_training:
            self.train()
        return output_seq_len


class SkipProjection(nn.Module):
    """Project per-chunk 1D encoder skip features to chunk-level embeddings.

    Pipeline: AttentionPool1d -> Linear -> (B, embedding_dim, n_chunks).
    Used to bring low-level encoder features into the transformer output
    space for UNet-style fusion before 2D pairwise conversion.

    Args:
        in_channels: Number of channels in the 1D encoder skip feature
        embedding_dim: Target embedding dimension (should match transformer output)
    """

    def __init__(self, in_channels: int, embedding_dim: int):
        super().__init__()
        self.pool = AttentionPool1d(in_channels)
        self.proj = nn.Linear(in_channels, embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim)

    def forward(self, x: Tensor, batch_size: int, n_chunks: int) -> Tensor:
        """Project 1D per-chunk features to chunk-level embeddings.

        Args:
            x: (B*n_chunks, C, L) encoder skip feature
            batch_size: batch size B
            n_chunks: number of chunks

        Returns:
            (B, embedding_dim, n_chunks) projected feature
        """
        x = self.pool(x)  # (B*n_chunks, C)
        x = x.view(batch_size, n_chunks, -1)  # (B, n_chunks, C)
        x = self.proj(x)  # (B, n_chunks, embedding_dim)
        x = self.norm(x)  # (B, n_chunks, embedding_dim)
        x = x.permute(0, 2, 1)  # (B, embedding_dim, n_chunks)
        return x


class SkipProjection2d(nn.Module):
    """Project per-chunk 1D encoder skip features to 2D pairwise feature maps.

    Pipeline: AttentionPool1d → Linear → outer concat → (B, 2*proj_dim, n, n).
    Used to bring encoder skip features into the 2D decoder space for
    UNet-style fusion at the decoder head.

    Args:
        in_channels: Number of channels in the 1D encoder skip feature
        proj_dim: Projection dimension for each chunk before outer product
    """

    def __init__(self, in_channels: int, proj_dim: int):
        super().__init__()
        self.pool = AttentionPool1d(in_channels)
        self.proj = nn.Linear(in_channels, proj_dim)
        self.norm = nn.LayerNorm(proj_dim)

    @property
    def out_channels(self) -> int:
        return self.proj.out_features * 2

    def forward(self, x: Tensor, batch_size: int, n_chunks: int) -> Tensor:
        """Project 1D per-chunk features to 2D pairwise feature maps.

        Args:
            x: (B*n_chunks, C, L) encoder skip feature
            batch_size: batch size B
            n_chunks: number of chunks

        Returns:
            (B, 2*proj_dim, n_chunks, n_chunks) 2D feature map
        """
        x = self.pool(x)  # (B*n_chunks, C)
        x = x.view(batch_size, n_chunks, -1)  # (B, n_chunks, C)
        x = self.proj(x)  # (B, n_chunks, proj_dim)
        x = self.norm(x)  # (B, n_chunks, proj_dim)
        # outer concat: (B, n, D) -> (B, 2D, n, n)
        x = x.permute(0, 2, 1)  # (B, proj_dim, n_chunks)
        B, D, N = x.shape
        x_i = x.unsqueeze(3).expand(B, D, N, N)  # (B, D, N, 1) -> (B, D, N, N)
        x_j = x.unsqueeze(2).expand(B, D, N, N)  # (B, D, 1, N) -> (B, D, N, N)
        return torch.cat([x_i, x_j], dim=1)  # (B, 2D, N, N)


class BottleneckConv2dBlock(nn.Module):
    """
    Bottleneck 2D residual block: channels → bottleneck_channels → channels.
    Inspired by Orca's decoder design (64→32→64 with dilated convolutions).

    Composed of two Conv2dBlocks:
      1. Compress: channels → bottleneck_channels (with dilation)
      2. Expand:   bottleneck_channels → channels (kernel_size=1, no dilation)
    A residual connection wraps around both blocks.

    Args:
        channels: Number of input (and output) channels
        bottleneck_ratio: Ratio to compress channels (e.g. 0.5 means half)
        kernel_size: Kernel width for the compress convolution
        dilation: Dilation for the compress convolution
        act_func: Activation function name
        dropout: Dropout probability
        norm: If True, apply batch norm
        order: Operation order string (same convention as Conv2dBlock)
        symmetric: If True, symmetrize output
    """

    def __init__(
        self,
        channels: int,
        bottleneck_ratio: float = 0.5,
        kernel_size: int = 3,
        dilation: int = 1,
        act_func: str = "relu",
        dropout: float = 0.0,
        norm: bool = True,
        order: str = "CDNRA",
        symmetric: bool = False,
    ) -> None:
        super().__init__()
        bottleneck_channels = max(1, int(channels * bottleneck_ratio))

        # Conv2dBlock 1: compress channels with dilated conv (no residual inside)
        self.compress_block = Conv2dBlock(
            in_channels=channels,
            out_channels=bottleneck_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            act_func=act_func,
            dropout=dropout,
            norm=norm,
            residual=False,
            order=order,
            symmetric=False,
        )

        # Conv2dBlock 2: expand back to original channels (no residual inside)
        self.expand_block = Conv2dBlock(
            in_channels=bottleneck_channels,
            out_channels=channels,
            kernel_size=kernel_size,
            dilation=1,
            act_func=act_func,
            dropout=dropout,
            norm=norm,
            residual=False,
            order=order,
            symmetric=False,
        )

        self.symmetric = Symmetric2d() if symmetric else None

    def forward(self, x: Tensor) -> Tensor:
        out = self.compress_block(x)
        out = self.expand_block(out)
        out = out + x  # residual connection
        if self.symmetric:
            out = self.symmetric(out)
        return out


class Conv2dBlock(nn.Module):
    """
    2D Convolutional layer followed by optional activation and pooling.
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Kernel width
        stride: Stride of the convolution
        padding: Padding for the convolution, can be an integer or "same"
        dilation: Dilation for the convolution
        act_func: Name of the activation function
        bias: If True, add a learnable bias to the convolution
        dropout: Dropout probability
        norm: If True, apply batch norm
        residual: If True, apply residual connection
        order: A string representing the order in which operations are
            to be performed on the input. For example, "CDNRA" means that the
            operations will be performed in the order: convolution, dropout,
            batch norm, residual addition, activation. Pooling is not included
            as it is always performed last.
        symmetric: If True, apply symmetric normalization to the output, forces
            the output to be symmetric by averaging the output and its transpose.
            This is useful for tasks where symmetry is desired.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: Union[int, str] = "same",
        dilation: int = 1,
        act_func: str = "relu",
        bias: bool = True,
        dropout: float = 0.0,
        norm: bool = True,
        residual: bool = True,
        order: str = "CDNRA",
        symmetric: bool = False,
    ) -> None:
        super().__init__()

        # Check operation order
        assert sorted(order) == [
            "A",  # Activation
            "C",  # Convolution
            "D",  # Dropout
            "N",  # Normalization
            "R",  # Residual
        ], (
            "The string supplied in order must contain one occurrence each of A, C, D, N and R."
        )
        self.order = order
        self.residual: Union[bool, nn.Module] = residual
        self.symmetric = Symmetric2d() if symmetric else None

        # normalization layer
        if norm:
            self.norm = nn.BatchNorm2d(out_channels)
        else:
            self.norm = nn.Identity()

        # convolution layer
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias,
        )

        # other layers
        self.act = Activation(act_func)
        self.dropout = Dropout(dropout)

        if self.residual:
            if in_channels == out_channels and stride == 1:
                self.residual = nn.Identity()
            else:
                self.residual = nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    padding="same",
                )

        assert len(set(self.order).difference(set("CDNRA"))) == 0, (
            "The string supplied in order contains a non-recognized letter."
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass

        Args:
            x : Input tensor of shape (N, C, L)

        Returns:
            Output tensor
        """
        if self.residual:
            x_input = self.residual(x)  # type: ignore[operator]

        for layer in self.order:
            if layer == "C":
                x = self.conv(x)
            elif layer == "N":
                x = self.norm(x)
            elif layer == "A":
                x = self.act(x)
            elif layer == "D":
                x = self.dropout(x)
            elif layer == "R":
                if self.residual:
                    x = torch.add(x, x_input)
        if self.symmetric:
            x = self.symmetric(x)
        return x


class Conv2dTower(nn.Module):
    def __init__(
        self,
        in_channels: int,
        stem_channels: int = 64,
        stem_kernel_size: int = 3,
        padding: Union[int, str] = "same",
        n_blocks: int = 9,
        channel_init: int = 64,
        channel_mult: float = 1,
        kernel_size: int = 3,
        dilation_init: int = 1,
        dilation_mult: float = 1,
        act_func: str = "relu",
        norm: bool = True,
        residual: bool = True,
        dropout: float = 0.0,
        order: str = "CDNRA",
        symmetric: bool = False,
        bottleneck: bool = False,
        bottleneck_ratio: float = 0.5,
        dilation_cycle: Optional[int] = None,
        skip_layers: Optional[List[int]] = None,
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.receptive_field = stem_kernel_size

        # add stem block, only convolution and activation
        self.blocks.append(
            Conv2dBlock(
                in_channels=in_channels,
                out_channels=stem_channels,
                kernel_size=stem_kernel_size,
                act_func=act_func,
                norm=False,
                residual=False,
                dropout=False,
                padding=padding,
                symmetric=symmetric,
            )
        )

        # Add the remaining n-1 blocks
        in_channels = stem_channels
        out_channels = channel_init
        dilation = dilation_init
        for i in range(n_blocks):
            if bottleneck and in_channels == int(out_channels):
                # Use bottleneck block when channels match (residual-friendly)
                self.blocks.append(
                    BottleneckConv2dBlock(
                        channels=int(out_channels),
                        bottleneck_ratio=bottleneck_ratio,
                        kernel_size=kernel_size,
                        dilation=int(dilation),
                        act_func=act_func,
                        dropout=dropout,
                        norm=norm,
                        order=order,
                        symmetric=symmetric,
                    )
                )
            else:
                self.blocks.append(
                    Conv2dBlock(
                        in_channels=in_channels,
                        out_channels=int(out_channels),
                        kernel_size=kernel_size,
                        dilation=int(dilation),
                        act_func=act_func,
                        norm=norm,
                        residual=residual,
                        dropout=dropout,
                        order=order,
                        padding=padding,
                        symmetric=symmetric,
                    )
                )

            # Update receptive field
            self.receptive_field += (kernel_size - 1) * int(dilation)

            if i == n_blocks - 1:
                self.out_channels = int(out_channels)
            else:
                in_channels = out_channels
                out_channels = int(out_channels * channel_mult)
                if dilation_cycle is not None and (i + 1) % dilation_cycle == 0:
                    dilation = dilation_init
                else:
                    dilation = dilation * dilation_mult

        # Resolve skip_layers: indices relative to all blocks (including stem, 0-based).
        # Negative indices supported (e.g. -1 = last block).
        n_total = len(self.blocks)
        self.skip_layers = sorted([idx % n_total for idx in (skip_layers or [])])
        self._skip_set = set(self.skip_layers)

    def get_skip_channels(self) -> List[int]:
        """Return output channels at each skip layer."""
        channels = []
        for idx in self.skip_layers:
            block = self.blocks[idx]
            if hasattr(block, "out_channels"):
                channels.append(block.out_channels)
            elif hasattr(block, "conv"):
                channels.append(block.conv.out_channels)
            else:
                # BottleneckConv2dBlock: channels == expand_block output
                channels.append(block.expand_block.conv.out_channels)
        return channels

    def forward(self, x: Tensor):
        skips = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in self._skip_set:
                skips.append(x)
        if self.skip_layers:
            return x, skips
        return x
