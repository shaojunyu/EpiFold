import torch
from torch import nn, Tensor
from typing import Optional, Union
from grelu.model.layers import Activation, Dropout

# TODO: Add docstrings


class Conv2dBlock(nn.Module):
    """
    2D Convolutional layer followed by optional activation and pooling.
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
    ) -> None:
        super().__init__()

        # Check operation order
        assert sorted(order) == [
            "A",  # Activation
            "C",  # Convolution
            "D",  # Dropout
            "N",  # Normalization
            "R",  # Residual
        ], "The string supplied in order must contain one occurrence each of A, C, D, N and R."
        self.order = order
        self.residual = residual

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

        assert (
            len(set(self.order).difference(set("CDNRA"))) == 0
        ), "The string supplied in order contains a non-recognized letter."

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass

        Args:
            x : Input tensor of shape (N, C, L)

        Returns:
            Output tensor
        """
        if self.residual:
            x_input = self.residual(x)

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

        return x


class Conv2dTower(nn.Module):
    def __init__(
        self,
        in_channels: int,
        stem_channels: int = 64,
        stem_kernel_size: int = 3,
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
            )
        )

        # Add the remaining n-1 blocks
        in_channels = stem_channels
        out_channels = channel_init
        dilation = dilation_init
        for i in range(n_blocks):
            self.blocks.append(
                Conv2dBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    act_func=act_func,
                    norm=norm,
                    residual=residual,
                    dropout=dropout,
                    order=order,
                )
            )

            # Update receptive field
            self.receptive_field += (kernel_size - 1) * dilation

            if i == n_blocks - 1:
                self.out_channels = out_channels
            else:
                in_channels = out_channels
                out_channels = int(out_channels * channel_mult)
                dilation = int(dilation * dilation_mult)

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return x
