import torch
import torch.nn as nn


class Symmetric2d(nn.Module):
    """
    Symmetrizes a 2D feature map by averaging it with its transpose.
    Supports input tensors with shape (..., L, L).
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies symmetry to the last two dimensions.

        Args:
            x (torch.Tensor): Input tensor of shape (..., L, L).

        Returns:
            torch.Tensor: Symmetrized tensor (x + x.T) / 2.
        """
        return (x + x.transpose(-2, -1)) / 2.0