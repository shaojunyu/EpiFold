"""
Normalization methods for chromatin interaction (Hi-C / HiChIP / Micro-C) matrices.

Four presets are provided:

log2
    Simple ``log2(balanced + 1)`` transformation.  Suitable for general use.

akita
    Local observed/expected normalization with adaptive coarse-graining,
    diagonal clipping, and symmetric log-space clipping.

    Reference: Fudenberg *et al.*, "Predicting 3D genome folding from DNA
    sequence with Akita", *Nature Methods* 17, 1111–1117 (2020).
    https://doi.org/10.1038/s41592-020-0958-x

orca
    Global observed/expected normalization using pre-computed
    distance-dependent expected values plus optional block-average
    downsampling.

    Reference: Zhou, "Sequence-based modeling of three-dimensional genome
    architecture from kilobase to chromosome scale", *Nature Genetics* 54,
    725–734 (2022).  https://doi.org/10.1038/s41588-022-01065-4

corigami
    C.Origami preprocessing: raw 10-kb contacts are quantised to
    float16, resized to the requested output grid, and transformed with
    natural ``log(count + 1)``.
"""

from typing import Optional, Union

import numpy as np
import cooler
import warnings
from cooltools.lib.numutils import (
    adaptive_coarsegrain,
    observed_over_expected,
    interp_nan,
    set_diag,
)

# Suppress cooltools divide-by-zero warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="cooltools")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def normalize_log2(
    clr: cooler.Cooler,
    region: Union[str, tuple],
    balance: bool = False,
) -> np.ndarray:
    """Simple log2(x + 1) normalization.

    Parameters
    ----------
    clr : cooler.Cooler
        Cooler object containing the contact matrix.
    region : str or tuple
        Genomic region, e.g. ``'chr1:0-1000000'`` or ``('chr1', 0, 1000000)``.
    balance : bool, optional
        Whether to use the ICE-balanced matrix (default ``False``).

    Returns
    -------
    np.ndarray
        2-D matrix of ``log2(counts + 1)`` values.
    """
    matrix = clr.matrix(balance=balance).fetch(region)
    return np.log2(matrix + 1)


def normalize_corigami(
    clr: cooler.Cooler,
    region: Union[str, tuple],
    output_size: int,
) -> np.ndarray:
    """Reproduce the contact-map target used by C.Origami.

    C.Origami extracts ``floor(window_bp / 10 kb)`` raw contact bins,
    stores chromosome diagonals as float16, resizes the square matrix to the
    model-output grid, and finally applies natural ``log1p``.
    """
    if output_size <= 0:
        raise ValueError("C.Origami output_size must be positive.")

    from cooler.util import parse_region
    from skimage.transform import resize

    _, start, end = parse_region(region, clr.chromsizes)
    if start is None or end is None:
        raise ValueError(
            f"C.Origami normalization requires a bounded region: {region}"
        )

    native_bins = int((end - start) // clr.binsize)
    if native_bins <= 0:
        raise ValueError(
            f"Region is shorter than one {clr.binsize}-bp bin: {region}"
        )

    matrix = clr.matrix(balance=False).fetch(region)
    matrix = matrix[:native_bins, :native_bins]
    matrix = np.nan_to_num(matrix.astype(np.float16))
    matrix = resize(matrix, (output_size, output_size), anti_aliasing=True)
    return np.log1p(matrix)


def normalize_akita(
    clr: cooler.Cooler,
    region: Union[str, tuple],
    diagonal_offset: int = 2,
    clip: float = 2.0,
) -> np.ndarray:
    """Akita-style local observed/expected normalization.

    Processing pipeline:

    1. Fetch balanced and raw matrices.
    2. Clip near-diagonal values by the median of the reference diagonal.
    3. Adaptive coarse-graining to fill NaN-sparse regions.
    4. Compute local observed/expected ratio.
    5. Log-transform and symmetrically clip to ``[-clip, clip]``.
    6. Interpolate remaining NaNs.

    Parameters
    ----------
    clr : cooler.Cooler
        Cooler object.
    region : str or tuple
        Genomic region.
    diagonal_offset : int, optional
        Number of near-diagonal diagonals to clip (default ``2``).
    clip : float, optional
        Symmetric clip bound for log(O/E) values (default ``2.0``).

    Returns
    -------
    np.ndarray
        2-D clipped log(O/E) matrix with NaNs interpolated.

    Notes
    -----
    Follows the preprocessing described in Fudenberg *et al.* (2020),
    *Nature Methods* 17, 1111–1117.
    """
    balanced = clr.matrix(balance=True).fetch(region)
    raw = clr.matrix(balance=False).fetch(region)

    nan_mask = np.isnan(balanced)

    # Clip near-diagonal entries to the median of the reference diagonal
    clipval = np.nanmedian(np.diag(balanced, diagonal_offset))
    for i in range(diagonal_offset):
        set_diag(balanced, clipval, i)
    balanced = np.clip(balanced, 0, clipval)
    balanced[nan_mask] = np.nan

    # Adaptive coarse-graining to fill sparse regions
    smoothed = adaptive_coarsegrain(balanced, raw, cutoff=2, max_levels=8)

    # Local observed / expected
    nan_mask = np.isnan(smoothed)
    oe = observed_over_expected(smoothed, ~nan_mask)[0]

    # Log-transform → clip → interpolate NaNs
    log_oe = np.log(oe)
    log_oe = np.clip(log_oe, -clip, clip)
    log_oe = interp_nan(log_oe)

    return log_oe


def normalize_orca(
    clr: cooler.Cooler,
    region: Union[str, tuple],
    expected_npy: str,
    downsample_to: Optional[int] = None,
) -> np.ndarray:
    """Orca-style global observed/expected normalization.

    Processing pipeline:

    1. Fetch balanced and raw matrices.
    2. Adaptive coarse-graining.
    3. Build an expected-contact matrix from pre-computed
       distance-dependent values.
    4. Compute ``log(O / E)`` (with epsilon stabilization).
    5. Optionally downsample by block averaging.
    6. Interpolate remaining NaNs.

    Parameters
    ----------
    clr : cooler.Cooler
        Cooler object.
    region : str or tuple
        Genomic region.
    expected_npy : str
        Path to a ``.npy`` file of *log-space* expected contact frequencies
        indexed by genomic distance (in bins).
    downsample_to : int, optional
        If given, reduce matrix to this dimension via block averaging.

    Returns
    -------
    np.ndarray
        2-D log(O/E) matrix, optionally downsampled, with NaNs interpolated.

    Notes
    -----
    Follows the preprocessing described in Zhou (2022),
    *Nature Genetics* 54, 725–734.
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

    # log(O / E) with epsilon stabilization
    eps = np.min(expected)
    log_oe = np.log((observed + eps) / (expected + eps))

    # Optional block-average downsampling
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
