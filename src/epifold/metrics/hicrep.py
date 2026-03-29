#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simplified implementation of the HiCRep SCC algorithm.
Based on: https://github.com/dejunlin/hicrep
Input: two NumPy matrices
Output: SCC (Stratum-Adjusted Correlation Coefficient) correlation score

This version does not read cool/mcool files; it computes SCC directly from
user-provided NumPy matrices.
"""

import numpy as np
import scipy.sparse as sp
from typing import Optional, Union


def varVstran(n: Union[int, np.ndarray]) -> Union[float, np.ndarray]:
    """
    Compute the variance after variance-stabilizing transformation.

    Args:
        n: Size of the input data.

    Returns:
        Variance of the transformed input (with Bessel correction).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n < 2, np.nan, (1 + 1.0 / n) / 12.0)


def meanFilter(matrix: np.ndarray, h: int) -> np.ndarray:
    """
    Apply mean filtering to the input matrix (for dense NumPy matrices).

    Args:
        matrix: Input NumPy matrix.
        h: Filter radius (window size is 2*h+1).

    Returns:
        Filtered matrix.
    """
    if h <= 0:
        return matrix

    from scipy.ndimage import uniform_filter

    # Use uniform_filter for mean smoothing.
    # mode='constant' means values outside the boundary are treated as 0.
    filtered = uniform_filter(matrix, size=2 * h + 1, mode="constant")

    # Normalize border regions to match the behavior of the original implementation.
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
    Remove diagonal elements where diagonal index >= nDiags or == 0.

    Args:
        matrix: Input NumPy matrix.
        nDiags: Diagonal offset cutoff.
        keepMain: If True, keep the main diagonal; otherwise remove it.

    Returns:
        Matrix after removing specified diagonals.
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
    Convert input matrix to csr_matrix, where each row is one upper diagonal.

    Args:
        matrix: Input matrix.
        nDiags: Output diagonal index range [1, nDiags).

    Returns:
        csr_matrix where rows correspond to input diagonals.
    """
    n = matrix.shape[0]
    rows = []
    cols = []
    data = []

    # Iterate through each diagonal (from 1 to nDiags - 1).
    for diag_idx in range(1, nDiags):
        # Extract elements on this diagonal.
        diag_elements = np.diagonal(matrix, offset=diag_idx)
        for col_idx, value in enumerate(diag_elements):
            if value != 0:  # Keep non-zero elements only.
                rows.append(diag_idx - 1)  # Diagonal index becomes row index.
                cols.append(col_idx)  # Offset within diagonal becomes column index.
                data.append(value)

    # Create sparse matrix.
    result = sp.csr_matrix(
        (data, (rows, cols)), shape=(nDiags - 1, n), dtype=matrix.dtype
    )
    result.eliminate_zeros()
    return result


def sccByDiag(
    m1: Union[np.ndarray, sp.spmatrix], m2: Union[np.ndarray, sp.spmatrix], nDiags: int
) -> float:
    """
    Compute diagonal-wise HiCRep SCC score for two input matrices.

    Args:
        m1: Input contact matrix 1.
        m2: Input contact matrix 2.
        nDiags: Compute SCC over diagonal index range [1, nDiags).

    Returns:
        HiCRep SCC score.
    """
    # If input is a dense NumPy array, convert to sparse matrix first.
    if isinstance(m1, np.ndarray):
        m1 = sp.coo_matrix(m1)
    if isinstance(m2, np.ndarray):
        m2 = sp.coo_matrix(m2)

    # Convert each diagonal into one row of a csr_matrix.
    m1D = upperDiagCsr(m1.toarray(), nDiags)
    m2D = upperDiagCsr(m2.toarray(), nDiags)

    nSamplesD = (m1D + m2D).getnnz(axis=1)
    rowSumM1D = m1D.sum(axis=1).A1
    rowSumM2D = m2D.sum(axis=1).A1

    # Ignore divide-by-zero warnings because corresponding outputs do not
    # contribute to the final SCC score.
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = m1D.multiply(m2D).sum(axis=1).A1 - rowSumM1D * rowSumM2D / nSamplesD
        rhoD = cov / np.sqrt(
            (m1D.power(2).sum(axis=1).A1 - np.square(rowSumM1D) / nSamplesD)
            * (m2D.power(2).sum(axis=1).A1 - np.square(rowSumM2D) / nSamplesD)
        )
        wsD = nSamplesD * varVstran(nSamplesD)

        # Convert NaN/Inf values from division-by-zero to zero.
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
    Compute the HiCRep SCC score for two Hi-C contact matrices.

    This is the main interface function for direct SCC computation.

    Args:
        matrix1: First contact matrix (NumPy array).
        matrix2: Second contact matrix (NumPy array).
        h: Radius of the mean filter, default is 1 (window size 3x3).
            Suggested values for different resolutions:
            - 10kb: h=20
            - 25kb: h=10
            - 40kb: h=5
        max_distance: Only consider contacts up to this distance from the
                 main diagonal. If None, use the full matrix.
        normalize: Whether to normalize matrices by total sum.
        apply_smoothing: Whether to apply mean-filter smoothing.

    Returns:
        SCC score (typically in [-1, 1], where higher means stronger correlation).

    Example:
        >>> import numpy as np
        >>> # Assume two matrices were extracted from cool files
        >>> mat1 = np.random.rand(100, 100)
        >>> mat2 = np.random.rand(100, 100)
        >>> scc_score = calculate_scc(mat1, mat2, h=5, max_distance=50)
        >>> print(f"SCC score: {scc_score}")
    """
    # Validate inputs.
    assert matrix1.shape == matrix2.shape, (
        f"Input matrix shapes differ: {matrix1.shape} vs {matrix2.shape}"
    )
    assert matrix1.shape[0] == matrix1.shape[1], (
        f"Input matrix must be square: {matrix1.shape}"
    )

    # Determine maximum diagonal distance.
    if max_distance is None:
        nDiags = matrix1.shape[0]
    else:
        nDiags = min(max_distance, matrix1.shape[0])

    assert nDiags > 1, "max_distance must be greater than 1"

    # Copy matrices to avoid modifying original data.
    m1 = matrix1.copy().astype(float)
    m2 = matrix2.copy().astype(float)

    # Remove main diagonal and diagonals beyond nDiags.
    m1 = trimDiags(m1, nDiags, keepMain=False)
    m2 = trimDiags(m2, nDiags, keepMain=False)

    # Normalize.
    if normalize:
        sum1 = m1.sum()
        sum2 = m2.sum()
        if sum1 > 0:
            m1 = m1 / sum1
        if sum2 > 0:
            m2 = m2 / sum2

    # Apply smoothing.
    if apply_smoothing and h > 0:
        m1 = meanFilter(m1, h)
        m2 = meanFilter(m2, h)

    # Compute SCC.
    scc_score = sccByDiag(m1, m2, nDiags)

    return scc_score
