"""Evaluate Orca baseline and available EpiFold models on the common 1M field."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import add_region_metadata, matrix_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path("tmp/fig1_benchmark"))
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def evaluate_condition(
    condition: str,
    intervals: pd.DataFrame,
    original_prediction: np.ndarray,
    matched_prediction: np.ndarray,
    targets: np.ndarray,
    optimized_path: Path,
    n_jobs: int,
) -> tuple[list[dict], bool]:
    optimized = np.load(optimized_path, mmap_mode="r") if optimized_path.exists() else None
    if optimized is not None and len(optimized) != len(intervals):
        raise ValueError(
            f"Optimized {condition} prediction count {len(optimized)} != {len(intervals)}"
        )

    def score(local_index: int) -> list[dict]:
        row = intervals.iloc[local_index]
        original_idx = int(row.original_idx)
        target = targets[original_idx]
        methods = {
            "Original": original_prediction[original_idx],
            "EpiFold matched": matched_prediction[original_idx],
        }
        if optimized is not None:
            methods["EpiFold optimized"] = optimized[local_index]
        output = []
        for method, prediction in methods.items():
            metrics = matrix_metrics(
                prediction,
                target,
                inverse_transform=np.exp,
                primary_h=5,
                sensitivity_h=(2, 10),
            )
            output.append(
                add_region_metadata(
                    metrics,
                    benchmark="orca",
                    condition=condition,
                    target_definition="published_orca",
                    method=method,
                    region_id=original_idx,
                    chrom=row.chrom,
                    start=int(row.center_1m_start),
                    end=int(row.center_1m_end),
                )
            )
        return output

    nested = Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
        delayed(score)(i) for i in range(len(intervals))
    )
    return [row for region_rows in nested for row in region_rows], optimized is not None


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    intervals = pd.read_csv(
        args.workspace / "targets/orca_common_4m_intervals.csv"
    )
    if args.limit is not None:
        intervals = intervals.iloc[: args.limit].copy()
    source = root / "manuscript/benchmark/orca/results"
    all_rows = []
    parameter_rows = []
    for condition, stem in [("HFF", "hff"), ("H1ESC", "h1esc")]:
        original = np.load(
            source / f"orca_pred/orca_{stem}_pred.npy", mmap_mode="r"
        )
        target = np.load(
            source / f"orca_pred/orca_{stem}_targets.npy", mmap_mode="r"
        )
        matched = np.load(
            source / f"epifold_1m_{stem}/epifold_{stem}_pred.npy", mmap_mode="r"
        )
        optimized_path = (
            args.workspace / f"predictions/orca_{stem}_optimized_center.npy"
        )
        rows, optimized_available = evaluate_condition(
            condition,
            intervals,
            original,
            matched,
            target,
            optimized_path,
            args.n_jobs,
        )
        all_rows.extend(rows)
        parameter_rows.append(
            {
                "benchmark": "orca",
                "condition": condition,
                "effective_resolution_bp": 4000,
                "primary_scc_h": 5,
                "scc_sensitivity_h": "2;5;10",
                "diagonal_offset": 2,
                "inverse_transform": "exp",
                "target_definition": "published_orca",
                "n_regions": len(intervals),
                "optimized_available": optimized_available,
            }
        )
    output_dir = args.workspace / "data/by_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "orca_region_metrics.csv.gz"
    pd.DataFrame(all_rows).to_csv(output, index=False)
    pd.DataFrame(parameter_rows).to_csv(
        args.workspace / "data/orca_evaluation_parameters.csv", index=False
    )
    print(f"Saved {len(all_rows):,} rows to {output}")


if __name__ == "__main__":
    main()
