"""Recalculate the complete Akita benchmark under the Figure 1 contract."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from common import add_region_metadata, matrix_metrics
from epifold.utils import upper_triu2mat


MATRIX_SIZE = 448
DIAGONAL_OFFSET = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path("tmp/fig1_benchmark"))
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--n-regions", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def stratified_sample(regions: pd.DataFrame, n_regions: int, seed: int) -> pd.DataFrame:
    """Proportionally sample chromosome/10-Mb strata with exact total size."""
    if n_regions >= len(regions):
        return regions.copy()
    frame = regions.copy()
    frame["sample_stratum"] = (
        frame.chrom.astype(str) + ":" + (frame.start // 10_000_000).astype(str)
    )
    counts = frame.sample_stratum.value_counts().sort_index()
    raw = counts * n_regions / len(frame)
    quota = np.floor(raw).astype(int)
    remainder = n_regions - int(quota.sum())
    if remainder:
        order = (raw - quota).sort_values(ascending=False, kind="stable").index
        quota.loc[order[:remainder]] += 1
    rng = np.random.default_rng(seed)
    pieces = []
    for stratum, count in quota.items():
        group = frame.loc[frame.sample_stratum == stratum]
        pieces.append(group.sample(n=int(count), random_state=int(rng.integers(2**31))))
    return pd.concat(pieces).sort_values("source_row_index").reset_index(drop=True)


def evaluate_condition(
    condition: str,
    channel: int,
    regions: pd.DataFrame,
    akita_prediction: np.ndarray,
    akita_target: np.ndarray,
    matched_prediction: np.ndarray,
    optimized_prediction: np.ndarray,
    n_jobs: int,
) -> list[dict]:
    def score(local_index: int) -> list[dict]:
        row = regions.iloc[local_index]
        target_index = int(row.akita_test_index)
        target = upper_triu2mat(
            akita_target[target_index, :, channel], MATRIX_SIZE, DIAGONAL_OFFSET
        )
        methods = {
            "Original": upper_triu2mat(
                akita_prediction[target_index, :, channel],
                MATRIX_SIZE,
                DIAGONAL_OFFSET,
            ),
            "EpiFold matched": matched_prediction[int(row.source_row_index), channel],
            "EpiFold optimized": optimized_prediction[int(row.source_row_index), 0],
        }
        output = []
        for method, prediction in methods.items():
            metrics = matrix_metrics(
                prediction,
                target,
                inverse_transform=np.exp,
                primary_h=10,
                sensitivity_h=(5, 20),
                diagonal_offset=DIAGONAL_OFFSET,
            )
            output.append(
                add_region_metadata(
                    metrics,
                    benchmark="akita",
                    condition=condition,
                    target_definition="published_akita",
                    method=method,
                    region_id=target_index,
                    chrom=row.chrom,
                    start=int(row.start),
                    end=int(row.end),
                )
            )
        return output

    nested = Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
        delayed(score)(i) for i in range(len(regions))
    )
    return [row for region_rows in nested for row in region_rows]


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    result_root = root / "manuscript/benchmark/akita/results"
    akita_dir = result_root / "akita_pred"
    akita_prediction = np.load(akita_dir / "akita_test_pred.npy", mmap_mode="r")
    akita_target = np.load(akita_dir / "akita_test_target.npy", mmap_mode="r")
    matched_dir = result_root / "epifold_sequence_1m"
    matched_prediction = np.load(matched_dir / "pred.npy", mmap_mode="r")
    regions = pd.read_csv(matched_dir / "regions.csv")
    regions["source_row_index"] = np.arange(len(regions))
    regions = stratified_sample(regions, args.n_regions, args.seed)
    if args.limit is not None:
        regions = regions.iloc[: args.limit].copy()
    regions.to_csv(args.workspace / "targets/akita_sampled_intervals.csv", index=False)

    all_rows = []
    for condition, channel, optimized_name in [
        ("HFF", 0, "epifold_epi_hff_1m"),
        ("H1ESC", 1, "epifold_epi_h1esc_1m"),
    ]:
        optimized_dir = result_root / optimized_name
        optimized_prediction = np.load(optimized_dir / "pred.npy", mmap_mode="r")
        optimized_regions = pd.read_csv(optimized_dir / "regions.csv")
        compare_columns = ["akita_test_index", "chrom", "start", "end"]
        optimized_subset = optimized_regions.iloc[regions.source_row_index.to_numpy(int)]
        if not regions[compare_columns].reset_index(drop=True).equals(
            optimized_subset[compare_columns].reset_index(drop=True)
        ):
            raise ValueError(f"Region alignment differs for {condition}")
        all_rows.extend(
            evaluate_condition(
                condition,
                channel,
                regions,
                akita_prediction,
                akita_target,
                matched_prediction,
                optimized_prediction,
                args.n_jobs,
            )
        )

    output_dir = args.workspace / "data/by_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "akita_region_metrics.csv.gz"
    pd.DataFrame(all_rows).to_csv(output, index=False)
    parameters = pd.DataFrame(
        [
            {
                "benchmark": "akita",
                "effective_resolution_bp": 2048,
                "primary_scc_h": 10,
                "scc_sensitivity_h": "5;10;20",
                "diagonal_offset": 2,
                "inverse_transform": "exp",
                "target_definition": "published_akita",
                "n_regions_per_condition": len(regions),
                "sampling": "proportional_chromosome_10mb_stratified",
                "sampling_seed": args.seed,
            }
        ]
    )
    parameters.to_csv(args.workspace / "data/akita_evaluation_parameters.csv", index=False)
    print(f"Saved {len(all_rows):,} rows to {output}")


if __name__ == "__main__":
    main()
