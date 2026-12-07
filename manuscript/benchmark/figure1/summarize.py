"""Combine region-level benchmark metrics and calculate paired summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    METRICS,
    clustered_mean_ci,
    paired_block_bootstrap_ci,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path("tmp/fig1_benchmark"))
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    return parser.parse_args()


def summarize_group(
    group: pd.DataFrame, n_bootstrap: int
) -> tuple[list[dict], list[dict]]:
    keys = {
        name: group.iloc[0][name]
        for name in ["benchmark", "condition", "target_definition"]
    }
    summaries: list[dict] = []
    improvements: list[dict] = []
    for method, method_frame in group.groupby("method", sort=False):
        for metric in METRICS:
            if metric not in method_frame or not method_frame[metric].notna().any():
                continue
            low, high = clustered_mean_ci(
                method_frame, metric, n_bootstrap=n_bootstrap
            )
            summaries.append(
                {
                    **keys,
                    "method": method,
                    "metric": metric,
                    "n_regions": len(method_frame),
                    "n_blocks": method_frame.block_10mb.nunique(),
                    "mean": method_frame[metric].mean(),
                    "median": method_frame[metric].median(),
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )

    baseline = group.loc[group.method == "Original"]
    id_cols = ["region_id", "chrom", "start", "end", "block_10mb"]
    for method in ["EpiFold matched", "EpiFold optimized"]:
        candidate = group.loc[group.method == method]
        if candidate.empty:
            continue
        paired = baseline[id_cols + METRICS].merge(
            candidate[id_cols + METRICS],
            on=id_cols,
            suffixes=("_original", "_candidate"),
            validate="one_to_one",
        )
        for metric in METRICS:
            if metric not in baseline or metric not in candidate:
                continue
            if not baseline[metric].notna().any() or not candidate[metric].notna().any():
                continue
            if metric == "mse":
                paired["delta"] = paired[f"{metric}_original"] - paired[
                    f"{metric}_candidate"
                ]
                wins = paired[f"{metric}_candidate"] < paired[f"{metric}_original"]
            else:
                paired["delta"] = paired[f"{metric}_candidate"] - paired[
                    f"{metric}_original"
                ]
                wins = paired[f"{metric}_candidate"] > paired[f"{metric}_original"]
            low, high = paired_block_bootstrap_ci(
                paired, "delta", n_bootstrap=n_bootstrap
            )
            original_mean = paired[f"{metric}_original"].mean()
            improvement = paired.delta.mean() / abs(original_mean) * 100
            improvements.append(
                {
                    **keys,
                    "method": method,
                    "metric": metric,
                    "n_regions": len(paired),
                    "n_blocks": paired.block_10mb.nunique(),
                    "original_mean": original_mean,
                    "candidate_mean": paired[f"{metric}_candidate"].mean(),
                    "mean_improvement": paired.delta.mean(),
                    "improvement_percent": improvement,
                    "paired_win_rate": float(wins.mean()),
                    "improvement_ci95_low": low,
                    "improvement_ci95_high": high,
                    "improvement_percent_ci95_low": low / abs(original_mean) * 100,
                    "improvement_percent_ci95_high": high / abs(original_mean) * 100,
                }
            )
    return summaries, improvements


def main() -> None:
    args = parse_args()
    data_dir = args.workspace / "data"
    files = sorted((data_dir / "by_benchmark").glob("*_region_metrics.csv.gz"))
    if not files:
        data_dir = args.workspace
        files = sorted(data_dir.glob("*_region_metrics.csv"))
    if not files:
        raise FileNotFoundError("No per-benchmark region metric files found")
    metrics = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    metrics.to_csv(data_dir / "region_metrics.csv.gz", index=False)

    all_summaries: list[dict] = []
    all_improvements: list[dict] = []
    group_cols = ["benchmark", "condition", "target_definition"]
    for _, group in metrics.groupby(group_cols, sort=False):
        summaries, improvements = summarize_group(group, args.n_bootstrap)
        all_summaries.extend(summaries)
        all_improvements.extend(improvements)
    pd.DataFrame(all_summaries).to_csv(
        data_dir / "summary_metrics.csv", index=False
    )
    pd.DataFrame(all_improvements).to_csv(
        data_dir / "paired_improvements.csv", index=False
    )
    parameter_files = sorted(data_dir.glob("*_evaluation_parameters.csv"))
    if parameter_files:
        pd.concat([pd.read_csv(path) for path in parameter_files], ignore_index=True).to_csv(
            data_dir / "evaluation_parameters.csv", index=False
        )
    print(f"Combined {len(metrics):,} method-region rows from {len(files)} files")


if __name__ == "__main__":
    main()
