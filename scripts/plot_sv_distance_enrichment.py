#!/usr/bin/env python3
"""Plot distance-normalized enrichment from an EpiFold SV prediction archive."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction_npz", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resolution", type=int, default=5_000)
    parser.add_argument("--zoom_mb", type=float, default=1.0)
    parser.add_argument("--vmax", type=float, default=3.0)
    parser.add_argument("--pseudocount_fraction", type=float, default=0.05)
    return parser.parse_args()


def distance_enrichment(
    raw: np.ndarray, pseudocount_fraction: float
) -> np.ndarray:
    """Return positive log2 observed/expected, using each diagonal as expected."""
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError("Expected a square contact matrix")
    raw = np.maximum(np.asarray(raw, dtype=np.float64), 0)
    n = raw.shape[0]
    enriched = np.zeros_like(raw)
    for distance in range(n):
        rows = np.arange(n - distance)
        cols = rows + distance
        values = raw[rows, cols]
        expected = float(np.mean(values))
        pseudocount = max(expected * pseudocount_fraction, 1e-6)
        scores = np.log2((values + pseudocount) / (expected + pseudocount))
        enriched[rows, cols] = scores
        enriched[cols, rows] = scores
    return np.maximum(enriched, 0).astype(np.float32)


def triangle(
    axis: plt.Axes,
    matrix: np.ndarray,
    start_mb: float,
    end_mb: float,
    title: str,
    vmax: float,
):
    n = matrix.shape[0]
    edges = np.linspace(start_mb, end_mb, n + 1)
    row_edges = edges[:, None]
    col_edges = edges[None, :]
    x_mesh = (row_edges + col_edges) / 2
    y_mesh = (col_edges - row_edges) / 2
    lower_mask = np.tril(np.ones((n, n), dtype=bool), k=-1)
    mesh = axis.pcolormesh(
        x_mesh,
        y_mesh,
        np.ma.array(matrix, mask=lower_mask),
        cmap="Reds",
        vmin=0,
        vmax=vmax,
        shading="flat",
        rasterized=True,
    )
    axis.axvline(0, color="#D89000", linestyle="--", linewidth=1)
    axis.set_xlim(start_mb, end_mb)
    axis.set_ylim(0, (end_mb - start_mb) / 2)
    axis.set_aspect("equal")
    axis.set_title(title)
    axis.set_xlabel("derivative coordinate relative to junction (Mb)")
    axis.set_ylabel("half contact separation (Mb)")
    return mesh


def main() -> None:
    args = parse_args()
    archive = np.load(args.prediction_npz)
    observed_raw = archive["experimental_raw"]
    if "prediction_raw" in archive:
        predicted_raw = archive["prediction_raw"]
    else:
        predicted_raw = np.maximum(np.exp2(archive["prediction_log2"]) - 1, 0)

    observed = distance_enrichment(observed_raw, args.pseudocount_fraction)
    predicted = distance_enrichment(predicted_raw, args.pseudocount_fraction)
    center = observed.shape[0] // 2
    radius = round(args.zoom_mb * 1_000_000 / args.resolution)
    bounds = slice(center - radius, center + radius)
    observed = observed[bounds, bounds]
    predicted = predicted[bounds, bounds]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    for axis, matrix, title in (
        (axes[0], observed, "Experimental distance enrichment"),
        (axes[1], predicted, "EpiFold SV distance enrichment"),
    ):
        mesh = triangle(
            axis, matrix, -args.zoom_mb, args.zoom_mb, title, args.vmax
        )
        fig.colorbar(
            mesh,
            ax=axis,
            shrink=0.72,
            label="positive log2(contact / distance-expected)",
        )
    fig.suptitle(
        "SJALL068279 ARID1B enhancer--BCL11B derivative | distance-normalized"
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
