"""Loop calling on EpiFold HiChIP contact matrices.

EpiFold predicts (and the matching mcool targets store) a 2 Mb contact matrix
per window at 5 kb resolution as ``log2(counts + 1)`` (unbalanced).  This module
calls chromatin loops directly on such a matrix — no mcool / ICE balancing
required — so the same caller works on model predictions and on real data.

Public API
----------
``call_loops(matrix, params)`` is the entry point: it takes a single 2-D
matrix plus a :class:`LoopParams` configuration and returns a list of
:class:`LoopCall` (or a ``pandas.DataFrame`` with ``return_dataframe=True``).
Bin indices in the output are local to the input matrix.

Two methods are available via ``params.method``:

``"poisson"`` (default, recommended)
    Distance-adaptive, HiCCUPS-style.  For each pixel the expected count under
    the no-loop null is ``lambda = donut_enrichment(O/E) * E_dist`` — being
    distance-aware, it applies the same statistical bar to sparse long-range
    pixels as to dense short-range ones.  Significance is a Poisson test with
    Benjamini-Hochberg FDR stratified by genomic distance.  This recovers
    sparse long-range loops that a flat count threshold misses.

``"donut"``
    Simpler flat thresholds on the distance-normalised O/E and the donut
    local-enrichment, with a global minimum count.  Higher precision at low
    recall, but distance-blind (misses faint long-range loops).

Defaults were tuned on K562 H3K27ac (5 kb) against FitHiChIP loops; the
``min_dist`` / ``min_count`` knobs trade precision against recall (raising
``min_dist`` removes near-diagonal domain structure cheaply; raising
``min_count`` trades recall for precision).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Union

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.stats import poisson

__all__ = [
    "LoopParams",
    "LoopCall",
    "call_loops",
]


# ---------------------------------------------------------------------------
# Configuration / output containers
# ---------------------------------------------------------------------------
@dataclass
class LoopParams:
    """Configuration for :func:`call_loops`.

    Distances are expressed in **bins** (the matrix is resolution-agnostic);
    at 5 kb resolution, ``min_dist_bins=10`` is 50 kb and ``max_dist_bins=200``
    is 1 Mb.

    Parameters
    ----------
    method : str
        ``"poisson"`` (default) or ``"donut"``.
    min_dist_bins, max_dist_bins : int
        Anchor-separation band to scan. Raising ``min_dist_bins`` is the
        cheapest precision lever (removes near-diagonal domain/stripe signal).
    donut_w, donut_p : int
        Outer radius and inner-hole radius (bins) of the square donut used to
        estimate the local background.
    fold_thresh : float
        Minimum focal enrichment ``obs / expected`` to be a candidate.
    min_oe : float
        Minimum distance-normalised O/E (``obs / exp_d``).  Unlike ``min_count``
        this scales with the distance-decay, so it applies the same relative bar
        to short- and long-range pixels.  Default 0 (disabled).
    min_count : float
        Absolute (linear) count floor; rejects 1-2 count artefacts.
    nms_radius : int
        Non-max-suppression radius (bins): the strongest pixel suppresses
        weaker ones within this Chebyshev distance.
    fdr : float
        Benjamini-Hochberg FDR (``method="poisson"`` only).
    oe_thresh : float
        Minimum distance-normalised O/E (``method="donut"`` only).
    is_log2 : bool
        If ``True`` (default) the input is ``log2(counts+1)`` and is converted
        back to linear counts internally; if ``False`` the input is treated as
        raw linear counts.
    exclude_edge : bool
        Drop candidate pixels within ``donut_w`` bins of the matrix border,
        where the zero-padded donut background is unreliable (default ``True``).
    """

    method: str = "poisson"
    min_dist_bins: int = 10
    max_dist_bins: int = 200
    donut_w: int = 5
    donut_p: int = 2
    fold_thresh: float = 2.0
    min_oe: float = 0.0
    min_count: float = 18.0
    nms_radius: int = 2
    fdr: float = 0.01
    oe_thresh: float = 2.0
    is_log2: bool = True
    exclude_edge: bool = True

    def __post_init__(self):
        if self.method not in ("poisson", "donut"):
            raise ValueError(f"method must be 'poisson' or 'donut', got {self.method!r}")
        if self.donut_p >= self.donut_w:
            raise ValueError("donut_p (inner hole) must be smaller than donut_w (outer)")


@dataclass
class LoopCall:
    """A single called loop (bin indices local to the input matrix)."""

    bin1: int            # upstream anchor bin (i < j)
    bin2: int            # downstream anchor bin
    distance: int        # bin2 - bin1, in bins
    obs: float           # linear contact count at the pixel
    expected: float      # local null expectation (lambda)
    fold: float          # obs / expected (focal enrichment)
    score: float         # ranking score: -log10(p) (poisson) or fold (donut)


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------
def _expected_by_distance(obs: np.ndarray) -> np.ndarray:
    """``E[i, j] = mean(obs over diagonal |i - j|)``, broadcast to full shape."""
    n = obs.shape[0]
    exp_diag = np.empty(n, dtype=np.float64)
    for d in range(n):
        exp_diag[d] = np.mean(np.diagonal(obs, offset=d))
    idx = np.arange(n)
    return exp_diag[np.abs(idx[:, None] - idx[None, :])]


def _donut_mean(mat: np.ndarray, w: int, p: int) -> np.ndarray:
    """Mean over a square donut: outer ``(2w+1)`` square minus inner ``(2p+1)``."""
    outer_n = (2 * w + 1) ** 2
    inner_n = (2 * p + 1) ** 2
    outer_sum = uniform_filter(mat, size=2 * w + 1, mode="constant", cval=0.0) * outer_n
    inner_sum = uniform_filter(mat, size=2 * p + 1, mode="constant", cval=0.0) * inner_n
    return (outer_sum - inner_sum) / (outer_n - inner_n)


def _bh_reject(pvals: np.ndarray, fdr: float) -> np.ndarray:
    """Benjamini-Hochberg: boolean mask of rejected (significant) tests."""
    n = pvals.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(pvals)
    ranked = pvals[order]
    passed = ranked <= fdr * (np.arange(1, n + 1) / n)
    if not passed.any():
        return np.zeros(n, dtype=bool)
    return pvals <= ranked[np.where(passed)[0].max()]


def _nms(ii, jj, scores, radius):
    """Greedy non-max suppression; returns list of (i, j, score), strongest first."""
    order = np.argsort(scores)[::-1]
    ti, tj, ts = ii[order], jj[order], scores[order]
    suppressed = np.zeros(order.size, dtype=bool)
    out = []
    for k in range(order.size):
        if suppressed[k]:
            continue
        ci, cj = ti[k], tj[k]
        out.append((int(ci), int(cj), float(ts[k])))
        suppressed |= (np.abs(ti - ci) <= radius) & (np.abs(tj - cj) <= radius)
    return out


def _prepare(matrix: np.ndarray, params: LoopParams):
    """Return (obs, exp_d, oe, lam, fold) arrays from the input matrix."""
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"expected a square 2-D matrix, got shape {m.shape}")

    obs = (np.power(2.0, m) - 1.0) if params.is_log2 else m
    obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0)
    obs[obs < 0] = 0.0

    exp_d = _expected_by_distance(obs)
    with np.errstate(divide="ignore", invalid="ignore"):
        oe = np.where(exp_d > 0, obs / exp_d, 0.0)
    oe = np.nan_to_num(oe, nan=0.0, posinf=0.0, neginf=0.0)

    lam = np.clip(_donut_mean(oe, params.donut_w, params.donut_p) * exp_d, 1e-6, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        fold = np.where(lam > 0, obs / lam, 0.0)
    fold = np.nan_to_num(fold, nan=0.0, posinf=0.0, neginf=0.0)
    return obs, exp_d, oe, lam, fold


def _candidate_mask(n: int, params: LoopParams) -> np.ndarray:
    """Upper-triangular distance band, optionally excluding unreliable edges."""
    idx = np.arange(n)
    dist = idx[None, :] - idx[:, None]
    mask = (dist >= params.min_dist_bins) & (dist <= params.max_dist_bins)
    if params.exclude_edge:
        e = params.donut_w
        edge_ok = np.ones((n, n), dtype=bool)
        edge_ok[:e, :] = edge_ok[-e:, :] = edge_ok[:, :e] = edge_ok[:, -e:] = False
        mask &= edge_ok
    return mask


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def call_loops(
    matrix: np.ndarray,
    params: LoopParams | None = None,
    *,
    return_dataframe: bool = False,
) -> Union[List[LoopCall], "object"]:
    """Call chromatin loops on a single contact matrix.

    Parameters
    ----------
    matrix : np.ndarray
        Square ``(N, N)`` contact matrix. By default interpreted as
        ``log2(counts + 1)`` (set ``params.is_log2=False`` for raw counts).
    params : LoopParams, optional
        Caller configuration. Defaults to the tuned :class:`LoopParams`.
    return_dataframe : bool, optional
        If ``True`` return a ``pandas.DataFrame`` (one row per loop) instead of
        a list of :class:`LoopCall`.

    Returns
    -------
    list[LoopCall] or pandas.DataFrame
        Upper-triangle loop pixels (``bin1 < bin2``), sorted by descending
        score. Empty if no loops pass.
    """
    if params is None:
        params = LoopParams()

    obs, exp_d, oe, lam, fold = _prepare(matrix, params)
    n = obs.shape[0]
    cand = (_candidate_mask(n, params)
            & (fold >= params.fold_thresh)
            & (obs  >= params.min_count)
            & (oe   >= params.min_oe))

    if params.method == "donut":
        cand &= oe >= params.oe_thresh

    ii, jj = np.where(cand)
    if ii.size == 0:
        return _format([], obs, lam, fold, return_dataframe)

    if params.method == "poisson":
        o = obs[ii, jj]
        pvals = np.clip(poisson.sf(o - 1, lam[ii, jj]), 1e-300, 1.0)
        d = jj - ii
        reject = np.zeros(ii.size, dtype=bool)
        for dd in np.unique(d):
            sel = np.where(d == dd)[0]
            reject[sel] = _bh_reject(pvals[sel], params.fdr)
        if not reject.any():
            return _format([], obs, lam, fold, return_dataframe)
        ii, jj = ii[reject], jj[reject]
        scores = -np.log10(pvals[reject])
    else:  # donut
        scores = fold[ii, jj]

    selected = _nms(ii, jj, scores, params.nms_radius)
    return _format(selected, obs, lam, fold, return_dataframe)


def _format(selected, obs, lam, fold, return_dataframe):
    loops = [
        LoopCall(
            bin1=i, bin2=j, distance=j - i,
            obs=float(obs[i, j]), expected=float(lam[i, j]),
            fold=float(fold[i, j]), score=float(s),
        )
        for i, j, s in selected
    ]
    if not return_dataframe:
        return loops
    import pandas as pd
    return pd.DataFrame(
        [vars(l) for l in loops],
        columns=["bin1", "bin2", "distance", "obs", "expected", "fold", "score"],
    )
