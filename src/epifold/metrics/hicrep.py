#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简易版本的HiCRep SCC算法
基于https://github.com/dejunlin/hicrep 实现
输入：两个numpy矩阵
输出：SCC相关性分数

该版本不需要读取cool/mcool文件，直接对用户提供的numpy矩阵计算SCC
"""

import numpy as np
import scipy.sparse as sp
from typing import Optional, Union


def varVstran(n: Union[int, np.ndarray]) -> Union[float, np.ndarray]:
    """
    计算方差稳定化变换后数据的方差

    Args:
        n: 输入数据的大小

    Returns:
        排序后输入数据的方差（带Bessel校正）
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n < 2, np.nan, (1 + 1.0 / n) / 12.0)


def meanFilter(matrix: np.ndarray, h: int) -> np.ndarray:
    """
    对输入矩阵应用均值滤波（针对密集numpy矩阵）

    Args:
        matrix: 输入的numpy矩阵
        h: 滤波器的半径（滤波窗口大小为 2*h+1）

    Returns:
        滤波后的矩阵
    """
    if h <= 0:
        return matrix

    from scipy.ndimage import uniform_filter

    # 使用uniform_filter进行均值滤波
    # mode='constant'表示边界外的值为0
    filtered = uniform_filter(matrix, size=2 * h + 1, mode="constant")

    # 对边缘进行归一化处理，模拟原始实现
    n, m = matrix.shape
    for i in range(n):
        for j in range(m):
            rowDist = min(i, n - 1 - i)
            colDist = min(j, m - 1 - j)
            nDim1 = h + 1 + min(rowDist, h)
            nDim2 = h + 1 + min(colDist, h)
            nNeighbors = nDim1 * nDim2
            filtered[i, j] = filtered[i, j] * ((2 * h + 1) ** 2) / nNeighbors

    return filtered


def trimDiags(matrix: np.ndarray, nDiags: int, keepMain: bool = False) -> np.ndarray:
    """
    移除对角线索引 >= nDiags 或 == 0 的对角元素

    Args:
        matrix: 输入的numpy矩阵
        nDiags: 对角线偏移量截断值
        keepMain: 如果为True，保留主对角线元素；否则移除

    Returns:
        移除指定对角线后的矩阵
    """
    result = matrix.copy()
    n, m = result.shape

    for i in range(n):
        for j in range(m):
            gDist = abs(i - j)
            if gDist >= nDiags or (not keepMain and gDist == 0):
                result[i, j] = 0

    return result


def upperDiagCsr(matrix: np.ndarray, nDiags: int) -> sp.csr_matrix:
    """
    将输入矩阵转换为csr_matrix，其中每一行对应输入上三角的一条对角线

    Args:
        matrix: 输入矩阵
        nDiags: 输出对角线索引范围 [1, nDiags)

    Returns:
        csr_matrix，其行为输入的对角线
    """
    n = matrix.shape[0]
    rows = []
    cols = []
    data = []

    # 遍历每条对角线（从第1条到第nDiags-1条）
    for diag_idx in range(1, nDiags):
        # 提取该对角线的元素
        diag_elements = np.diagonal(matrix, offset=diag_idx)
        for col_idx, value in enumerate(diag_elements):
            if value != 0:  # 只保存非零元素
                rows.append(diag_idx - 1)  # 对角线索引成为行索引
                cols.append(col_idx)  # 对角线中的偏移成为列索引
                data.append(value)

    # 创建稀疏矩阵
    result = sp.csr_matrix(
        (data, (rows, cols)), shape=(nDiags - 1, n), dtype=matrix.dtype
    )
    result.eliminate_zeros()
    return result


def sccByDiag(
    m1: Union[np.ndarray, sp.spmatrix], m2: Union[np.ndarray, sp.spmatrix], nDiags: int
) -> float:
    """
    计算两个输入矩阵的对角线HiCRep SCC分数

    Args:
        m1: 输入接触矩阵1
        m2: 输入接触矩阵2
        nDiags: 计算对角线索引范围 [1, nDiags) 的SCC分数

    Returns:
        HiCRep SCC分数
    """
    # 如果输入是密集numpy数组，先转换为稀疏矩阵
    if isinstance(m1, np.ndarray):
        m1 = sp.coo_matrix(m1)
    if isinstance(m2, np.ndarray):
        m2 = sp.coo_matrix(m2)

    # 将每条对角线转换为csr_matrix的一行
    m1D = upperDiagCsr(m1.toarray(), nDiags)
    m2D = upperDiagCsr(m2.toarray(), nDiags)

    nSamplesD = (m1D + m2D).getnnz(axis=1)
    rowSumM1D = m1D.sum(axis=1).A1
    rowSumM2D = m2D.sum(axis=1).A1

    # 忽略除零警告，因为输出中相应的元素不会对SCC分数产生贡献
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = m1D.multiply(m2D).sum(axis=1).A1 - rowSumM1D * rowSumM2D / nSamplesD
        rhoD = cov / np.sqrt(
            (m1D.power(2).sum(axis=1).A1 - np.square(rowSumM1D) / nSamplesD)
            * (m2D.power(2).sum(axis=1).A1 - np.square(rowSumM2D) / nSamplesD)
        )
        wsD = nSamplesD * varVstran(nSamplesD)

        # 将除零产生的NaN和Inf转换为零
        wsNan2Zero = np.nan_to_num(wsD, copy=True, posinf=0.0, neginf=0.0)
        rhoNan2Zero = np.nan_to_num(rhoD, copy=True, posinf=0.0, neginf=0.0)

    return rhoNan2Zero @ wsNan2Zero / wsNan2Zero.sum()


def calculate_scc(
    matrix1: np.ndarray,
    matrix2: np.ndarray,
    h: int = 1,
    max_distance: Optional[int] = None,
    normalize: bool = True,
    apply_smoothing: bool = True,
) -> float:
    """
    计算两个Hi-C接触矩阵的HiCRep SCC分数

    这是主要的接口函数，用户可以直接调用此函数计算SCC分数

    Args:
        matrix1: 第一个接触矩阵（numpy数组）
        matrix2: 第二个接触矩阵（numpy数组）
        h: 均值滤波器的半径，默认为1（窗口大小为3x3）
                对于不同的分辨率，建议：
                - 10kb: h=20
                - 25kb: h=10
                - 40kb: h=5
        max_distance: 只考虑距离主对角线最多这个距离的接触
                     如果为None，使用整个矩阵
        normalize: 是否对矩阵进行归一化（除以总和）
        apply_smoothing: 是否应用均值滤波平滑

    Returns:
        SCC分数（范围通常在-1到1之间，值越高表示相关性越强）

    示例:
        >>> import numpy as np
        >>> # 假设从cool文件中提取了两个矩阵
        >>> mat1 = np.random.rand(100, 100)
        >>> mat2 = np.random.rand(100, 100)
        >>> scc_score = calculate_scc(mat1, mat2, h=5, max_distance=50)
        >>> print(f"SCC score: {scc_score}")
    """
    # 检查输入
    assert matrix1.shape == matrix2.shape, (
        f"输入矩阵形状不同: {matrix1.shape} vs {matrix2.shape}"
    )
    assert matrix1.shape[0] == matrix1.shape[1], f"输入矩阵必须是方阵: {matrix1.shape}"

    # 确定最大对角线距离
    if max_distance is None:
        nDiags = matrix1.shape[0]
    else:
        nDiags = min(max_distance, matrix1.shape[0])

    assert nDiags > 1, "max_distance必须大于1"

    # 复制矩阵以避免修改原始数据
    m1 = matrix1.copy().astype(float)
    m2 = matrix2.copy().astype(float)

    # 移除主对角线和超过nDiags的对角线
    m1 = trimDiags(m1, nDiags, keepMain=False)
    m2 = trimDiags(m2, nDiags, keepMain=False)

    # 归一化
    if normalize:
        sum1 = m1.sum()
        sum2 = m2.sum()
        if sum1 > 0:
            m1 = m1 / sum1
        if sum2 > 0:
            m2 = m2 / sum2

    # 应用平滑
    if apply_smoothing and h > 0:
        m1 = meanFilter(m1, h)
        m2 = meanFilter(m2, h)

    # 计算SCC
    scc_score = sccByDiag(m1, m2, nDiags)

    return scc_score
