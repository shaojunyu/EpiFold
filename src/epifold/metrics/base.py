import numpy as np
import warnings

# Track if boundary_mode warning has been shown
_boundary_mode_warning_shown = False


def MSE(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def RMSE(y_true, y_pred):
    return np.sqrt(MSE(y_true, y_pred))


# This function is adapted from cooltools.api.insulation.py
def __set_diag(arr, x, i=0, copy=False):
    """
    Rewrite the i-th diagonal of a matrix with a value or an array of values.
    Supports 2D arrays, square or rectangular. In-place by default.

    Parameters
    ----------
    arr : 2-D array
        Array whose diagonal is to be filled.
    x : scalar or 1-D vector of correct length
        Values to be written on the diagonal.
    i : int, optional
        Which diagonal to write to. Default is 0.
        Main diagonal is 0; upper diagonals are positive and
        lower diagonals are negative.
    copy : bool, optional
        Return a copy. Diagonal is written in-place if false.
        Default is False.

    Returns
    -------
    Array with diagonal filled.

    Notes
    -----
    Similar to numpy.fill_diagonal, but allows for kth diagonals as well.
    This solution was borrowed from
    http://stackoverflow.com/questions/9958577/changing-the-values-of-the-diagonal-of-a-matrix-in-numpy

    """
    if copy:
        arr = arr.copy()
    # Convert array to float type if trying to set NaN values
    if np.isnan(x).any() if hasattr(x, "__iter__") else np.isnan(x):
        arr = arr.astype(float)
    start = max(i, -arr.shape[1] * i)
    stop = max(0, (arr.shape[1] - i)) * arr.shape[1]
    step = arr.shape[1] + 1
    arr.flat[start:stop:step] = x
    return arr


# This function is adapted from cooltools.api.insulation.py
def insulation_score_from_matrix(
    mat, window=10, ignore_diags=2, norm_by_median=True, boundary_mode="nan"
):
    """
    Calculate insulation score from a dense square contact matrix.
    Insulation score is defined as the mean of the contacts in the bin
    divided by the mean of contacts in the surrounding bins.

    Parameters
    ----------
    mat : numpy.array
        A dense square matrix of Hi-C contact frequencies.
        May contain nans, for example, in rows/columns excluded from the analysis.

    window : int, optional
        The width of the sliding window used to compute the insulation score.
        The default is 10.

    ignore_diags : int, optional
        If > 0, ignore interactions within `ignore_diags` of the diagonal.
        Commonly, Hi-C pseudopoins are polluted by short-range contacts,
        so it is a good idea to ignore the first few diagonals.
        The default is 2.

    norm_by_median : bool, optional
        If True, normalize the insulation score by its NaN-median.
        The default is True.

    boundary_mode : str, optional
        How to handle boundary positions where the diamond window is incomplete.
        - "nan": Set boundary positions to NaN (default, recommended).
        - "compute": Compute scores using partial windows at boundaries.
          Note: This may introduce edge artifacts.
        The default is "nan".

    Returns
    -------
    score : ndarray
        An array of insulation scores, normalized by the median if `norm_by_median` is True.
        If boundary_mode="nan", the first (window-1) and last (window-1) positions
        will be NaN due to incomplete diamond windows at the boundaries.
    """
    global _boundary_mode_warning_shown

    if boundary_mode not in ("nan", "compute"):
        raise ValueError(
            f"boundary_mode must be 'nan' or 'compute', got '{boundary_mode}'"
        )

    if boundary_mode == "compute" and not _boundary_mode_warning_shown:
        warnings.warn(
            "boundary_mode='compute' uses partial windows at matrix boundaries, "
            "which may introduce edge artifacts in the insulation score. "
            "Consider using boundary_mode='nan' (default) for more reliable results.",
            UserWarning,
            stacklevel=2,
        )
        _boundary_mode_warning_shown = True

    # Ensure matrix is float type to handle NaN values
    mat = mat.astype(float)

    if ignore_diags:
        mat = mat.copy()
        for i in range(-ignore_diags + 1, ignore_diags):
            __set_diag(mat, np.nan, i)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        N = mat.shape[0]
        score = np.nan * np.ones(N)

        if boundary_mode == "nan":
            # Only iterate over positions where the diamond window is complete
            # Positions 0 to window-2 and N-window+1 to N-1 will remain NaN
            for i in range(window - 1, N - window + 1):
                # Diamond region: rows [i-window+1, i], cols [i, i+window-1]
                score[i] = np.nanmean(mat[i - window + 1 : i + 1, i : i + window])
        else:  # boundary_mode == "compute"
            # Compute scores for all positions, including partial windows at boundaries
            for i in range(0, N):
                lo = max(0, i + 1 - window)
                hi = min(i + window, N)
                score[i] = np.nanmean(mat[lo : i + 1, i:hi])

        if norm_by_median:
            score /= np.nanmedian(score)

    score[score == 0] = np.nan
    # take log2 of the score
    score = np.log2(score)
    score[~np.isfinite(score)] = np.nan

    return score


def distance_stratified_correlation(mat1, mat2, max_distance=None):
    """
    Calculate distance-stratified correlation between two Hi-C contact matrices.

    Parameters
    ----------
    mat1 : numpy.ndarray
        First Hi-C contact matrix (square)
    mat2 : numpy.ndarray
        Second Hi-C contact matrix (square)
    max_distance : int, optional
        Maximum genomic distance to consider. If None, use matrix size.

    Returns
    -------
    correlations : numpy.ndarray
        Array of correlation coefficients for each distance
    distances : numpy.ndarray
        Array of genomic distances corresponding to correlations
    """
    if mat1.shape != mat2.shape:
        raise ValueError("Input matrices must have the same shape")

    n = mat1.shape[0]
    if max_distance is None:
        max_distance = n

    correlations = []
    distances = []

    # Calculate correlation for each diagonal
    for d in range(max_distance):
        # Extract values from diagonal d
        diag1 = np.diagonal(mat1, offset=d)
        diag2 = np.diagonal(mat2, offset=d)

        # Remove nan values
        mask = ~(np.isnan(diag1) | np.isnan(diag2))
        diag1 = diag1[mask]
        diag2 = diag2[mask]

        # Calculate correlation if we have enough valid values
        if len(diag1) > 1:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                corr = np.corrcoef(diag1, diag2)[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)
                    distances.append(d)

    return np.array(correlations), np.array(distances)
