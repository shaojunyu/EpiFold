#!/usr/bin/env python3
"""Plot aligned raw, REF-predicted, and ALT-predicted intra contact maps."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_npz", required=True)
    parser.add_argument("--prediction_npz", required=True)
    parser.add_argument("--variant_effects", required=True)
    parser.add_argument("--rsid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resolution", type=int, default=5_000)
    parser.add_argument("--zoom_size", type=int, default=500_000)
    parser.add_argument("--patch_bins", type=int, default=3)
    return parser.parse_args()


def add_markers(
    ax: plt.Axes, row: pd.Series, resolution: int, patch_bins: int
) -> None:
    snp_mb = float(row.var_from) / 1e6
    ax.axvline(snp_mb, color="#00BFC4", linestyle="--", linewidth=0.9)
    ax.axhline(snp_mb, color="#00BFC4", linestyle="--", linewidth=0.9)
    half_width_mb = patch_bins * resolution / 2e6
    x_mb = (float(row.phe_to) - 1) / 1e6
    y_mb = (float(row.phe_from) - 1) / 1e6
    for x, y in ((x_mb, y_mb), (y_mb, x_mb)):
        ax.add_patch(
            Rectangle(
                (x - half_width_mb, y - half_width_mb),
                2 * half_width_mb,
                2 * half_width_mb,
                fill=False,
                edgecolor="black",
                linewidth=1.35,
            )
        )


def main() -> None:
    args = parse_args()
    table = pd.read_csv(args.variant_effects)
    selected = table[(table.var_id == args.rsid) & (table.status == "ok")]
    if len(selected) != 1:
        raise ValueError(f"Expected one valid row for {args.rsid}, found {len(selected)}")
    row = selected.iloc[0]

    with np.load(args.raw_npz) as raw_data:
        raw = raw_data["log2_counts"].astype(np.float64)
        raw_start = int(raw_data["window_start"])
        raw_end = int(raw_data["window_end"])
    with np.load(args.prediction_npz) as pred_data:
        ref = pred_data["ref_prediction"].astype(np.float64)
        alt = pred_data["alt_prediction"].astype(np.float64)
        pred_start = int(pred_data["window_start"])
        pred_end = int(pred_data["window_end"])

    if (raw_start, raw_end) != (pred_start, pred_end):
        raise ValueError("Raw and prediction windows differ")
    if not (raw.shape == ref.shape == alt.shape):
        raise ValueError("Raw, REF, and ALT matrix shapes differ")

    start, end = raw_start, raw_end
    extent = [start / 1e6, end / 1e6, start / 1e6, end / 1e6]
    loop_center = (float(row.phe_from) + float(row.phe_to) - 1) / 2
    zoom_start = max(start, int(loop_center - args.zoom_size / 2))
    zoom_end = min(end, zoom_start + args.zoom_size)
    zoom_start = max(start, zoom_end - args.zoom_size)

    combined = np.concatenate([raw.ravel(), ref.ravel(), alt.ravel()])
    positive = combined[combined > 0]
    vmin = float(np.percentile(positive, 1)) if positive.size else 0.0
    vmax = float(np.percentile(combined, 99.8))
    matrices = [raw, ref, alt]
    titles = ["Raw CD4 Hi-C", "REF prediction", "ALT prediction"]

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 10.1), constrained_layout=True)
    image = None
    for col, (matrix, title) in enumerate(zip(matrices, titles)):
        for row_index in range(2):
            ax = axes[row_index, col]
            image = ax.imshow(
                matrix,
                cmap="YlOrRd",
                vmin=vmin,
                vmax=vmax,
                origin="lower",
                extent=extent,
                interpolation="nearest",
                rasterized=True,
            )
            if row_index == 0:
                ax.set_title(f"{title}: complete 4 Mb")
            else:
                ax.set_title(f"{title}: {args.zoom_size / 1e3:g}-kb zoom")
                ax.set_xlim(zoom_start / 1e6, zoom_end / 1e6)
                ax.set_ylim(zoom_start / 1e6, zoom_end / 1e6)
            add_markers(ax, row, args.resolution, args.patch_bins)
            ax.set_xlabel(f"{row.phe_chr} position (Mb)")
            if col == 0:
                ax.set_ylabel(f"{row.phe_chr} position (Mb)")
            ax.set_aspect("equal")

    fig.colorbar(
        image,
        ax=axes,
        shrink=0.72,
        label="log2(count + 1), shared scale",
    )
    fig.suptitle(
        f"{args.rsid} {row.ref}>{row.alt} | cyan=SNP, black boxes=reported loop 3x3-bin footprint"
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=190)
    plt.close(fig)
    print(f"shared color scale: {vmin:g} to {vmax:g}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
