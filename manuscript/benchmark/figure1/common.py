"""Shared metric and genomic-block bootstrap utilities for Figure 1."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter


METHOD_ORDER = ["Original", "EpiFold matched", "EpiFold optimized"]
METRICS = ["pearson", "insulation_pearson", "scc", "mse"]


def upper_triangle_values(
    prediction: np.ndarray, target: np.ndarray, diagonal_offset: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    if prediction.shape != target.shape or prediction.ndim != 2:
        raise ValueError(
            f"Expected equal square matrices, got {prediction.shape} and {target.shape}"
        )
    tri = np.triu_indices(prediction.shape[0], diagonal_offset)
    pred = np.asarray(prediction[tri], dtype=np.float64)
    obs = np.asarray(target[tri], dtype=np.float64)
    valid = np.isfinite(pred) & np.isfinite(obs)
    return pred[valid], obs[valid]


def finite_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def mask_near_diagonal(matrix: np.ndarray, diagonal_offset: int = 2) -> np.ndarray:
    result = np.nan_to_num(np.asarray(matrix, dtype=np.float64), copy=True)
    n = result.shape[0]
    for offset in range(-(diagonal_offset - 1), diagonal_offset):
        if offset >= 0:
            i = np.arange(n - offset)
            result[i, i + offset] = 0
        else:
            i = np.arange(n + offset)
            result[i - offset, i] = 0
    return result


def fast_scc(matrix1: np.ndarray, matrix2: np.ndarray, h: int) -> float:
    """Numerically equivalent dense HiCRep SCC without Python pixel loops.

    This reproduces ``epifold.metrics.calculate_scc(..., normalize=False)``
    for a full-distance matrix. The reference implementation repeatedly loops
    over every pixel and sparse-matrix element, which is prohibitively slow for
    the 13,474 Akita region/condition combinations.
    """
    size = matrix1.shape[0]

    def smooth(matrix: np.ndarray) -> np.ndarray:
        value = np.asarray(matrix, dtype=np.float64).copy()
        np.fill_diagonal(value, 0)
        if h <= 0:
            return value
        value = uniform_filter(value, size=2 * h + 1, mode="constant")
        distance = np.minimum(np.arange(size), np.arange(size)[::-1])
        counts = h + 1 + np.minimum(distance, h)
        value *= (2 * h + 1) ** 2 / np.multiply.outer(counts, counts)
        return value

    first, second = smooth(matrix1), smooth(matrix2)
    correlations = []
    weights = []
    for diagonal in range(1, size):
        x = np.diagonal(first, offset=diagonal)
        y = np.diagonal(second, offset=diagonal)
        present = (x + y) != 0
        n = int(present.sum())
        if n < 2:
            correlations.append(0.0); weights.append(0.0); continue
        x, y = x[present], y[present]
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        denominator = np.sqrt(np.dot(x_centered, x_centered) * np.dot(y_centered, y_centered))
        correlations.append(0.0 if denominator == 0 else np.dot(x_centered, y_centered) / denominator)
        weights.append((n + 1) / 12.0)
    weights_array = np.asarray(weights)
    if weights_array.sum() == 0:
        return np.nan
    return float(np.dot(correlations, weights_array) / weights_array.sum())


def matrix_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    inverse_transform: Callable[[np.ndarray], np.ndarray],
    primary_h: int,
    sensitivity_h: Iterable[int] = (),
    diagonal_offset: int = 2,
) -> dict[str, float]:
    pred_values, target_values = upper_triangle_values(
        prediction, target, diagonal_offset=diagonal_offset
    )
    result = {
        "pearson": finite_pearson(pred_values, target_values),
        "mse": float(np.mean(np.square(pred_values - target_values))),
    }

    pred_linear = mask_near_diagonal(
        inverse_transform(np.asarray(prediction, dtype=np.float64)), diagonal_offset
    )
    target_linear = mask_near_diagonal(
        inverse_transform(np.asarray(target, dtype=np.float64)), diagonal_offset
    )
    all_h = list(dict.fromkeys([primary_h, *sensitivity_h]))
    for h in all_h:
        value = fast_scc(pred_linear, target_linear, h=int(h))
        result[f"scc_h{h}"] = value
        if h == primary_h:
            result["scc"] = value
    return result


def add_region_metadata(
    metrics: dict[str, float],
    *,
    benchmark: str,
    condition: str,
    target_definition: str,
    method: str,
    region_id: int,
    chrom: str,
    start: int,
    end: int,
) -> dict[str, str | int | float]:
    return {
        "benchmark": benchmark,
        "condition": condition,
        "target_definition": target_definition,
        "method": method,
        "region_id": int(region_id),
        "chrom": str(chrom),
        "start": int(start),
        "end": int(end),
        "block_10mb": f"{chrom}:{int(start) // 10_000_000}",
        **metrics,
    }


def clustered_mean_ci(
    frame: pd.DataFrame,
    metric: str,
    *,
    n_bootstrap: int = 2000,
    seed: int = 20260814,
) -> tuple[float, float]:
    grouped = [x[metric].to_numpy(float) for _, x in frame.groupby("block_10mb")]
    if not grouped:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        selected = rng.integers(0, len(grouped), size=len(grouped))
        draws[i] = np.mean(np.concatenate([grouped[j] for j in selected]))
    return tuple(np.quantile(draws, [0.025, 0.975]))


def paired_block_bootstrap_ci(
    paired: pd.DataFrame,
    delta_column: str,
    *,
    n_bootstrap: int = 2000,
    seed: int = 20260814,
) -> tuple[float, float]:
    grouped = [
        x[delta_column].to_numpy(float) for _, x in paired.groupby("block_10mb")
    ]
    if not grouped:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        selected = rng.integers(0, len(grouped), size=len(grouped))
        draws[i] = np.mean(np.concatenate([grouped[j] for j in selected]))
    return tuple(np.quantile(draws, [0.025, 0.975]))
