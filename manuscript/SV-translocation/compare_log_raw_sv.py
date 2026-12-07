#!/usr/bin/env python3
"""Compare matched log-H3K27ac and raw-H3K27ac SV predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from filter_sv_stripes import plot_prediction_ablation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log_npz", required=True)
    parser.add_argument("--raw_npz", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vmax", type=float, default=4.0)
    args = parser.parse_args()

    with np.load(args.log_npz) as data:
        observed = data["experimental_log2"].astype(np.float32)
        log_prediction = data["prediction_log2"].astype(np.float32)
    with np.load(args.raw_npz) as data:
        raw_observed = data["experimental_log2"].astype(np.float32)
        raw_prediction = data["prediction_log2"].astype(np.float32)
    if not np.array_equal(observed, raw_observed):
        raise ValueError("The two prediction archives do not have the same target")

    # Both archives use the original chr6-first display. Reverse them to the
    # paper-aligned chr14-first display expected by the corrected annotations.
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    plot_prediction_ablation(
        output,
        observed[::-1, ::-1],
        log_prediction[::-1, ::-1],
        raw_prediction[::-1, ::-1],
        args.vmax,
        "Raw-H3K27ac model prediction",
    )
    print(f"Wrote {output}")
    print(f"Wrote {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
