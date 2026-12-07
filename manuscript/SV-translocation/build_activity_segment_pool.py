#!/usr/bin/env python3
"""Build a diverse pool of H3K27ac-active half-windows for SV hard negatives."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pyBigWig


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bw_file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude_chroms", default="chr6,chr14")
    parser.add_argument("--window_size", type=int, default=2_000_000)
    parser.add_argument("--summary_bin", type=int, default=50_000)
    parser.add_argument("--per_chrom", type=int, default=60)
    parser.add_argument("--min_separation", type=int, default=1_000_000)
    parser.add_argument("--resolution", type=int, default=5_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    excluded = {x.strip() for x in args.exclude_chroms.split(",") if x.strip()}
    bw = pyBigWig.open(args.bw_file)
    rows = []
    for chrom, chrom_size in bw.chroms().items():
        if chrom in excluded or chrom_size < args.window_size:
            continue
        n_bins = max(1, int(np.ceil(chrom_size / args.summary_bin)))
        values = np.asarray(
            [0.0 if x is None else x for x in bw.stats(chrom, 0, chrom_size, nBins=n_bins, type="mean")],
            dtype=np.float64,
        )
        values[~np.isfinite(values)] = 0.0
        bins_per_window = max(1, int(round(args.window_size / (chrom_size / n_bins))))
        if len(values) < bins_per_window:
            continue
        scores = np.convolve(values, np.ones(bins_per_window), mode="valid") / bins_per_window
        chosen_starts = []
        for index in np.argsort(scores)[::-1]:
            center = int((index + bins_per_window / 2) * chrom_size / n_bins)
            start = max(0, min(chrom_size - args.window_size, center - args.window_size // 2))
            start = (start // args.resolution) * args.resolution
            if any(abs(start - previous) < args.min_separation for previous in chosen_starts):
                continue
            chosen_starts.append(start)
            rows.append(
                {
                    "chrom": chrom,
                    "start": start,
                    "end": start + args.window_size,
                    "h3k27ac_mean": float(scores[index]),
                }
            )
            if len(chosen_starts) >= args.per_chrom:
                break
    bw.close()
    rows.sort(key=lambda row: (row["chrom"], -row["h3k27ac_mean"]))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["chrom", "start", "end", "h3k27ac_mean"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} active segments to {output}")


if __name__ == "__main__":
    main()
