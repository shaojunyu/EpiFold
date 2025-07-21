import torch
import torch.nn as nn


class Symmetric2d(nn.Module):
    """
    将 2D 特征图进行对称处理，适配 PyTorch 的 (B, C, H, W) 输入格式。
    """

    def __init__(self):
        super(Symmetric2d, self).__init__()

    def forward(self, x):
        """
        前向传播函数。
        Args:
            x (torch.Tensor): 输入张量，形状为 (B, C, H, W)
                              B = batch_size
                              C = channels (特征数)
                              H = height
                              W = width
        Returns:
            torch.Tensor: 输出张量，形状为 (B, C, H, W)
        """
        # 对称处理
        if x.dim() == 2:
            # 2D 张量 (C, L)
            return (x + x.t()) / 2.0
        if x.dim() == 3:
            # 3D 张量 (B, C, L)
            return (x + x.transpose(1, 2)) / 2.0
        elif x.dim() == 4:
            # 4D 张量 (B, C, H, W)
            return (x + x.transpose(2, 3)) / 2.0


class OneToTwo(nn.Module):
    """
    将 1D 序列特征转换为 2D 特征图，适配 PyTorch 的 (B, C, L) 输入格式。

    这个模块接收一个形状为 (batch, channels, seq_len) 的张量，
    并生成一个形状为 (batch, new_channels, seq_len, seq_len) 的张量，
    代表序列中每对元素之间的交互。
    输出格式为 (N, C, H, W)，可直接用于 nn.Conv2d。
    """

    def __init__(self, operation="mean"):
        """
        初始化函数。
        Args:
            operation (str): 用于组合成对特征的操作。
                             有效选项: 'concat', 'mean', 'max', 'multiply', 'multiply1'。
        """
        super(OneToTwo, self).__init__()
        self.operation = operation.lower()
        valid_operations = ["concat", "mean", "max", "multiply", "multiply1"]
        assert self.operation in valid_operations, f"不支持的操作: {self.operation}"

    def forward(self, oned):
        """
        前向传播函数。
        Args:
            oned (torch.Tensor): 输入张量，形状为 (B, C, L)
                                 B = batch_size
                                 C = channels (特征数)
                                 L = seq_len (序列长度)
        Returns:
            torch.Tensor: 输出的 2D 特征图。
        """
        # 获取输入张量的维度
        batch_size, channels, seq_len = oned.shape

        # 1. 创建 i 向量 (twod1)
        # 目标：创建一个 (B, C, L, L) 的张量，其中 twod1[b, c, i, j] = oned[b, c, i]
        # oned.unsqueeze(3) -> (B, C, L, 1)
        # .expand() 可以在不复制数据的情况下扩展维度，更高效
        twod1 = oned.unsqueeze(3).expand(-1, -1, -1, seq_len)

        # 2. 创建 j 向量 (twod2)
        # 目标：创建一个 (B, C, L, L) 的张量，其中 twod2[b, c, i, j] = oned[b, c, j]
        # oned.unsqueeze(2) -> (B, C, 1, L)
        twod2 = oned.unsqueeze(2).expand(-1, -1, seq_len, -1)

        # 3. 根据指定的操作组合 twod1 和 twod2
        if self.operation == "concat":
            # 沿通道维度 (dim=1) 进行拼接
            # 输出形状: (B, 2*C, L, L)
            twod = torch.cat((twod1, twod2), dim=1)

        elif self.operation == "multiply":
            # 逐元素相乘
            # 输出形状: (B, C, L, L)
            twod = twod1 * twod2

        elif self.operation == "multiply1":
            # 输出形状: (B, C, L, L)
            twod = (twod1 + 1) * (twod2 + 1) - 1

        else:  # 'mean' or 'max'
            # 将 twod1 和 twod2 堆叠起来以便进行归约操作
            # torch.stack 在新维度上堆叠，这里我们选择 dim=0
            # stacked shape: (2, B, C, L, L)
            stacked = torch.stack((twod1, twod2), dim=0)

            if self.operation == "mean":
                # 沿新创建的维度 (dim=0) 求均值
                twod = torch.mean(stacked, dim=0)

            elif self.operation == "max":
                # 沿新创建的维度 (dim=0) 求最大值
                twod = torch.max(stacked, dim=0).values

            # 两种操作的输出形状都是: (B, C, L, L)

        return twod


class ConcatDist2D(nn.Module):
    """
    将成对的序列距离矩阵拼接到 2D 特征图中。
    适配 PyTorch 的 (B, C, L, L) 输入格式。
    """

    def __init__(self):
        super(ConcatDist2D, self).__init__()

    def forward(self, inputs):
        """
        前向传播函数。
        Args:
            inputs (torch.Tensor): 输入张量，形状为 (B, C, L, L)
                                   B = batch_size
                                   C = channels (特征数)
                                   L = seq_len (序列长度)
        Returns:
            torch.Tensor: 输出张量，形状为 (B, C+1, L, L)
        """
        # PyTorch 输入格式为 (B, C, L, L)
        # inputs.shape -> (batch_size, channels, seq_len, seq_len)
        batch_size, _, seq_len, _ = inputs.shape

        # 1. 创建位置序列 [0, 1, ..., L-1]
        # 使用 inputs.device 确保新张量与输入在同一设备上 (CPU/GPU)
        pos = torch.arange(0, seq_len, device=inputs.device)

        # 2. 通过广播创建 i 和 j 矩阵
        # pos.view(1, -1) -> [[0, 1, ..., L-1]] (形状: 1, L)
        # pos.view(-1, 1) -> [[0], [1], ..., [L-1]] (形状: L, 1)
        # 广播机制会自动将它们扩展为 (L, L) 的矩阵进行计算
        matrix_repr1 = pos.view(-1, 1)  # i 向量
        matrix_repr2 = pos.view(1, -1)  # j 向量

        # 3. 计算距离矩阵 dist[i, j] = |i - j|
        dist = torch.abs(matrix_repr1 - matrix_repr2)

        # 4. 转换类型并调整维度以匹配输入
        dist = dist.float()  # 转换为 float 类型

        # 将 dist 从 (L, L) 扩展到 (B, 1, L, L) 以便拼接
        # .unsqueeze(0) 增加通道维度 -> (1, L, L)
        # .unsqueeze(0) 增加批次维度 -> (1, 1, L, L)
        dist = dist.unsqueeze(0).unsqueeze(0)

        # 使用 expand 替代 repeat/tile，更高效
        # 将批次维度扩展到与输入相同的大小
        dist = dist.expand(batch_size, -1, -1, -1)

        # 5. 沿通道维度 (dim=1) 拼接
        # tf.concat(..., axis=-1) -> torch.cat(..., dim=1)
        return torch.cat([inputs, dist], dim=1)
