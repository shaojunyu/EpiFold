#!/usr/bin/env python3
"""Plot the raw CD4 Hi-C matrix for a published loop-QTL interval."""

from __future__ import annotations

import argparse
from pathlib import Path

import cooler
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcool", required=True)
    parser.add_argument("--variant_effects", required=True)
    parser.add_argument("--rsid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resolution", type=int, default=5_000)
    parser.add_argument("--zoom_size", type=int, default=500_000)
    parser.add_argument("--patch_bins", type=int, default=3)
    return parser.parse_args()


def cooler_chrom(clr: cooler.Cooler, chrom: str) -> str:
    names = set(clr.chromnames)
    if chrom in names:
        return chrom
    bare = chrom.removeprefix("chr")
    if bare in names:
        return bare
    raise ValueError(f"{chrom} is absent from the cooler")


def add_markers(
    ax: plt.Axes,
    row: pd.Series,
    resolution: int,
    patch_bins: int,
) -> None:
    snp_mb = float(row.var_from) / 1e6
    ax.axvline(snp_mb, color="#00BFC4", linestyle="--", linewidth=1.0)
    ax.axhline(snp_mb, color="#00BFC4", linestyle="--", linewidth=1.0)

    # phe_from/phe_to are 1-based loop-bin coordinates.  Show the 3x3-bin
    # footprint used to quantify the loop, centred on that pixel.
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
                linewidth=1.4,
            )
        )


def main() -> None:
    args = parse_args()
    if args.patch_bins < 1 or args.patch_bins % 2 == 0:
        raise ValueError("--patch_bins must be a positive odd integer")

    table = pd.read_csv(args.variant_effects)
    selected = table[(table.var_id == args.rsid) & (table.status == "ok")]
    if len(selected) != 1:
        raise ValueError(f"Expected one valid row for {args.rsid}, found {len(selected)}")
    row = selected.iloc[0]

    clr = cooler.Cooler(f"{args.mcool}::resolutions/{args.resolution}")
    chrom = cooler_chrom(clr, str(row.phe_chr))
    start = int(row.window_start)
    end = int(row.window_end)
    raw = np.asarray(
        clr.matrix(balance=False).fetch((chrom, start, end)), dtype=np.float64
    )
    transformed = np.log2(raw + 1)
    extent = [start / 1e6, end / 1e6, start / 1e6, end / 1e6]

    loop_center = (float(row.phe_from) + float(row.phe_to) - 1) / 2
    zoom_start = max(start, int(loop_center - args.zoom_size / 2))
    zoom_end = min(end, zoom_start + args.zoom_size)
    zoom_start = max(start, zoom_end - args.zoom_size)

    positive = transformed[transformed > 0]
    vmin = float(np.percentile(positive, 1)) if positive.size else 0.0
    vmax = float(np.percentile(transformed, 99.8))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5), constrained_layout=True)
    im = axes[0].imshow(
        transformed,
        cmap="YlOrRd",
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        rasterized=True,
    )
    axes[0].set_title("Raw CD4 Hi-C: complete 4 Mb")
    axes[1].imshow(
        transformed,
        cmap="YlOrRd",
        vmin=vmin,
        vmax=vmax,
        origin="lower",
        extent=extent,
        interpolation="nearest",
        rasterized=True,
    )
    axes[1].set_xlim(zoom_start / 1e6, zoom_end / 1e6)
    axes[1].set_ylim(zoom_start / 1e6, zoom_end / 1e6)
    axes[1].set_title(f"Raw CD4 Hi-C: {args.zoom_size / 1e3:g}-kb zoom")
    for ax in axes:
        add_markers(ax, row, args.resolution, args.patch_bins)
        ax.set_xlabel(f"{row.phe_chr} position (Mb)")
        ax.set_ylabel(f"{row.phe_chr} position (Mb)")
        ax.set_aspect("equal")
    fig.colorbar(im, ax=axes, shrink=0.82, label="raw log2(count + 1)")
    fig.suptitle(
        f"{args.rsid} | cyan=SNP, black boxes=reported loop 3x3-bin footprint"
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)

    i = (int(row.phe_from) - 1 - start) // args.resolution
    j = (int(row.phe_to) - 1 - start) // args.resolution
    half = args.patch_bins // 2
    patch = raw[i - half : i + half + 1, j - half : j + half + 1]
    np.savez_compressed(
        output.with_suffix(".npz"),
        raw_counts=raw.astype(np.float32),
        log2_counts=transformed.astype(np.float32),
        loop_patch_raw_counts=patch.astype(np.float32),
        window_start=start,
        window_end=end,
        loop_bin_i=i,
        loop_bin_j=j,
    )
    print(f"loop centre raw count: {raw[i, j]:g}")
    print(f"loop 3x3 raw counts:\n{patch}")
    print(f"loop 3x3 raw sum: {patch.sum():g}")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
