#!/usr/bin/env python3
"""Compute an Orca-compatible genome-wide cis expected array.

The output is a one-dimensional NumPy array containing log expected balanced
contact frequencies indexed by genomic separation in bins.  It can be passed
directly to ``epifold.training.train --orca_expected_npy``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cooler
import cooltools
import numpy as np


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute a log-space cis expected array for Orca normalization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cool-file", required=True, help="Input .cool or .mcool file.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="Resolution to open from an .mcool file.",
    )
    parser.add_argument("--output", required=True, help="Output .npy path.")
    parser.add_argument(
        "--weight-name",
        default="weight",
        help="Cooler bin column containing multiplicative balancing weights.",
    )
    parser.add_argument(
        "--max-distance-bins",
        type=int,
        default=None,
        help="Number of distance entries to save. Must be at least the model output size.",
    )
    parser.add_argument(
        "--smooth-sigma",
        type=float,
        default=0.1,
        help="Log-space smoothing width used by cooltools.expected_cis.",
    )
    parser.add_argument("--nproc", type=int, default=1, help="Worker processes.")
    parser.add_argument(
        "--chunksize",
        type=int,
        default=10_000_000,
        help="Number of Cooler pixels processed per chunk.",
    )
    return parser.parse_args()


def cooler_uri(path: str, resolution: int | None) -> str:
    if "::" in path:
        return path
    if path.endswith(".mcool"):
        if resolution is None:
            raise ValueError("--resolution is required for an .mcool input")
        return f"{path}::resolutions/{resolution}"
    return path


def pooled_balanced_average(expected, distance: int) -> float:
    rows = expected.loc[expected["dist"] == distance]
    valid = rows["n_valid"].to_numpy(dtype=float)
    values = rows["balanced.sum"].to_numpy(dtype=float)
    denominator = np.nansum(valid)
    if denominator <= 0:
        return float("nan")
    return float(np.nansum(values) / denominator)


def build_expected(args: argparse.Namespace) -> np.ndarray:
    clr = cooler.Cooler(cooler_uri(args.cool_file, args.resolution))
    if args.weight_name not in clr.bins().columns:
        raise ValueError(
            f"No bins/{args.weight_name!s} column in {clr.uri}; balance the Cooler first"
        )

    logger.info(
        "Computing cis expected from %s with %d processes", clr.uri, args.nproc
    )
    table = cooltools.expected_cis(
        clr,
        smooth=True,
        aggregate_smoothed=True,
        smooth_sigma=args.smooth_sigma,
        clr_weight_name=args.weight_name,
        ignore_diags=0,
        chunksize=args.chunksize,
        nproc=args.nproc,
    )

    # aggregate_smoothed produces the same genome-wide value for every region
    # at a given distance.  The main diagonal is excluded from log smoothing,
    # so use its pooled balanced mean explicitly, matching the Orca resources.
    by_distance = table.groupby("dist", sort=True)["contact_frequency"].first()
    n_distances = int(by_distance.index.max()) + 1
    if args.max_distance_bins is not None:
        if args.max_distance_bins <= 0:
            raise ValueError("--max-distance-bins must be positive")
        n_distances = args.max_distance_bins

    values = np.full(n_distances, np.nan, dtype=np.float64)
    indices = by_distance.index.to_numpy(dtype=int)
    keep = indices < n_distances
    values[indices[keep]] = by_distance.to_numpy(dtype=float)[keep]
    values[0] = pooled_balanced_average(table, 0)

    valid = np.isfinite(values) & (values > 0)
    if not valid.any():
        raise RuntimeError("Expected calculation produced no positive finite values")
    if not valid.all():
        missing = np.flatnonzero(~valid)
        logger.warning(
            "Interpolating %d missing/non-positive expected distances", len(missing)
        )
        x = np.arange(n_distances)
        log_valid = np.log(values[valid])
        values[~valid] = np.exp(np.interp(x[~valid], x[valid], log_valid))

    return np.log(values)


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    log_expected = build_expected(args)
    np.save(output, log_expected)
    logger.info(
        "Saved %s: shape=%s, finite=%s, log range=[%.6f, %.6f]",
        output,
        log_expected.shape,
        bool(np.isfinite(log_expected).all()),
        float(log_expected.min()),
        float(log_expected.max()),
    )


if __name__ == "__main__":
    main()
