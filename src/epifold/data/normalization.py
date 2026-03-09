"""
Normalization methods for chromatin interaction (Hi-C/HiChIP/Micro-C) data.

Supports three normalization presets:
- log2: Simple log2(balanced + 1) transformation
- akita: Local observed/expected normalization
    (Fudenberg et al., Nature Methods 2020)
    ref: https://www.nature.com/articles/s41592-020-0958-x
- orca: Global observed/expected normalization with pre-computed expected values
    (Zhou, Nature Genetics 2022)
    ref: https://www.nature.com/articles/s41588-022-01065-4
"""

import numpy as np
from cooltools.lib.numutils import (
    adaptive_coarsegrain,
    observed_over_expected,
    interp_nan,
    set_diag,
)


def normalize_log2(clr, region, balance=False):
    """
    Simple log2(x + 1) normalization.

    Parameters
    ----------
    clr : cooler.Cooler
        Cooler object.
    region : str or tuple
        Genomic region, e.g. 'chr1:0-1000000' or ('chr1', 0, 1000000).
    balance : bool
        Whether to use balanced (ICE-normalized) matrix.

    Returns
    -------
    np.ndarray
        log2(matrix + 1)
    """
    matrix = clr.matrix(balance=balance).fetch(region)
    return np.log2(matrix + 1)


def normalize_akita(clr, region, diagonal_offset=2, clip=2.0):
    """
    Akita-style local observed/expected normalization.

    Steps:
    1. Fetch balanced and raw matrices
    2. Clip near-diagonal values by median of the reference diagonal
    3. Adaptive coarse-graining to fill NaN values
    4. Compute local observed/expected ratio
    5. Log transform and clip to [-clip, clip]
    6. Interpolate remaining NaNs

    Parameters
    ----------
    clr : cooler.Cooler
        Cooler object.
    region : str or tuple
        Genomic region.
    diagonal_offset : int
        Number of near-diagonal diagonals to clip (default: 2).
    clip : float
        Symmetric clip value for log(O/E) (default: 2.0).

    Returns
    -------
    np.ndarray
        Clipped log(O/E) matrix.
    """
    balanced = clr.matrix(balance=True).fetch(region)
    raw = clr.matrix(balance=False).fetch(region)

    nan_mask = np.isnan(balanced)

    # Clip near-diagonal values using median of the reference diagonal
    clipval = np.nanmedian(np.diag(balanced, diagonal_offset))
    for i in range(diagonal_offset):
        set_diag(balanced, clipval, i)
    balanced = np.clip(balanced, 0, clipval)
    balanced[nan_mask] = np.nan

    # Adaptive coarse-graining to fill sparse regions
    smoothed = adaptive_coarsegrain(balanced, raw, cutoff=2, max_levels=8)

    # Local observed/expected
    nan_mask = np.isnan(smoothed)
    oe = observed_over_expected(smoothed, ~nan_mask)[0]

    # Log transform, clip, and interpolate NaNs
    log_oe = np.log(oe)
    log_oe = np.clip(log_oe, -clip, clip)
    log_oe = interp_nan(log_oe)

    return log_oe


def normalize_orca(clr, region, expected_npy, downsample_to=None):
    """
    Orca-style global observed/expected normalization with pre-computed expected values.

    Steps:
    1. Fetch balanced and raw matrices
    2. Adaptive coarse-graining
    3. Compute global O/E using pre-computed distance-dependent expected values
    4. Log transform
    5. Optional downsampling by block averaging

    Parameters
    ----------
    clr : cooler.Cooler
        Cooler object.
    region : str or tuple
        Genomic region.
    expected_npy : str
        Path to pre-computed expected values (.npy file).
        These are log-space expected contact frequencies by genomic distance.
    downsample_to : int, optional
        Target matrix dimension for downsampling by block averaging.

    Returns
    -------
    np.ndarray
        log(O/E) matrix, optionally downsampled.
    """
    balanced = clr.matrix(balance=True).fetch(region)
    raw = clr.matrix(balance=False).fetch(region)

    # Adaptive coarse-graining
    observed = adaptive_coarsegrain(balanced, raw, max_levels=12)

    # Build expected matrix from pre-computed distance-dependent values
    expected_bydist = np.exp(np.load(expected_npy))
    n_bins = observed.shape[0]
    expected_bydist = expected_bydist[:n_bins]
    expected = expected_bydist[
        np.abs(np.arange(n_bins)[:, None] - np.arange(n_bins)[None, :])
    ]

    # Calculate log(O/E)
    eps = np.min(expected)
    log_oe = np.log((observed + eps) / (expected + eps))

    # Optional downsampling by block averaging
    if downsample_to is not None:
        factor = n_bins // downsample_to
        log_oe = np.nanmean(
            np.nanmean(
                np.reshape(log_oe, (downsample_to, factor, downsample_to, factor)),
                axis=3,
            ),
            axis=1,
        )

    return interp_nan(log_oe)
