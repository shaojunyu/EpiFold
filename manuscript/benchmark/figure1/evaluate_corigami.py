"""Evaluate final C.Origami matched/optimized predictions against two targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.transform import resize

from common import add_region_metadata, matrix_metrics
from epifold.metrics import insulation_score_from_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path("tmp/fig1_benchmark"))
    parser.add_argument("--n-jobs", type=int, default=12)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def normalize_corigami_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.nan_to_num(matrix.astype(np.float16))
    resized = resize(matrix, (256, 256), anti_aliasing=True)
    return np.log1p(resized).astype(np.float32)


def insulation_pearson(prediction: np.ndarray, target: np.ndarray) -> float:
    """Pearson correlation of insulation profiles in linear contact space."""
    inverse = lambda x: np.clip(np.expm1(np.asarray(x, dtype=np.float64)), 0, None)
    pred_score = insulation_score_from_matrix(
        inverse(prediction), window=30, boundary_mode="compute"
    )
    target_score = insulation_score_from_matrix(
        inverse(target), window=30, boundary_mode="compute"
    )
    valid = np.isfinite(pred_score) & np.isfinite(target_score)
    if valid.sum() < 2 or np.std(pred_score[valid]) == 0 or np.std(target_score[valid]) == 0:
        return np.nan
    return float(np.corrcoef(pred_score[valid], target_score[valid])[0, 1])


def reconstruct_npz_target(
    archive: np.lib.npyio.NpzFile, start: int, native_bins: int = 209
) -> np.ndarray:
    start_bin = start // 10_000
    matrix = np.zeros((native_bins, native_bins), dtype=np.float16)
    for diagonal in range(native_bins):
        values = archive[str(diagonal)][
            start_bin : start_bin + native_bins - diagonal
        ]
        index = np.arange(native_bins - diagonal)
        matrix[index, index + diagonal] = values
        if diagonal:
            matrix[index + diagonal, index] = values
    return normalize_corigami_matrix(matrix)


def build_targets(root: Path, intervals: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    npz_path = (
        root
        / "tmp/corigami/data/corigami_data/data/hg38/imr90/hic_matrix/chr15.npz"
    )
    with np.load(npz_path) as archive:
        published = np.stack(
            [
                reconstruct_npz_target(archive, int(row.start))
                for row in intervals.itertuples(index=False)
            ]
        )
    clr = cooler.Cooler(
        str(root / "tmp/corigami/data/4DNFIJTOIGOI.mcool")
        + "::resolutions/10000"
    )
    cooler_targets = []
    for row in intervals.itertuples(index=False):
        raw = clr.matrix(balance=False).fetch(
            (str(row.chrom), int(row.start), int(row.end))
        )[:209, :209]
        cooler_targets.append(normalize_corigami_matrix(raw))
    return published, np.stack(cooler_targets)


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    intervals = pd.read_csv(
        args.workspace / "targets/corigami_common_2m_intervals.csv"
    )
    if args.limit is not None:
        intervals = intervals.iloc[: args.limit].copy()
    matched_path = args.workspace / "predictions/corigami_matched.npy"
    optimized_path = args.workspace / "predictions/corigami_optimized_center.npy"
    if not matched_path.exists() or not optimized_path.exists():
        raise FileNotFoundError("Final matched and optimized predictions are required")
    matched = np.load(matched_path, mmap_mode="r")[: len(intervals)]
    optimized = np.load(optimized_path, mmap_mode="r")[: len(intervals)]
    original_all = np.load(
        root
        / "manuscript/benchmark/corigami/results/corigami_pred/"
        "corigami_imr90_predictions.npy",
        mmap_mode="r",
    )
    original_indices = intervals.original_idx.to_numpy(int)
    original = original_all[original_indices]
    if not (len(original) == len(matched) == len(optimized) == len(intervals)):
        raise ValueError("C.Origami prediction counts do not align")

    published_targets, cooler_targets = build_targets(root, intervals)
    target_dir = args.workspace / "targets"
    np.save(target_dir / "corigami_published_npz_targets.npy", published_targets)
    np.save(target_dir / "corigami_current_cooler_targets.npy", cooler_targets)
    methods = {
        "Original": original,
        "EpiFold matched": matched,
        "EpiFold optimized": optimized,
    }
    definitions = {
        "current_cooler_primary": cooler_targets,
        "published_corigami_npz_sensitivity": published_targets,
    }

    def score(target_definition: str, local_index: int) -> list[dict]:
        row = intervals.iloc[local_index]
        target = definitions[target_definition][local_index]
        output = []
        for method, predictions in methods.items():
            metrics = matrix_metrics(
                predictions[local_index],
                target,
                inverse_transform=lambda x: np.clip(np.expm1(x), 0, None),
                primary_h=2,
                sensitivity_h=(1, 5),
            )
            # Pixelwise Pearson is not informative for non-O/E C.Origami
            # contacts; use the previously established window-30 insulation
            # profile correlation instead.
            metrics.pop("pearson")
            metrics["insulation_pearson"] = insulation_pearson(
                predictions[local_index], target
            )
            output.append(
                add_region_metadata(
                    metrics,
                    benchmark="corigami",
                    condition="IMR90",
                    target_definition=target_definition,
                    method=method,
                    region_id=int(row.original_idx),
                    chrom=row.chrom,
                    start=int(row.start),
                    end=int(row.end),
                )
            )
        return output

    nested = Parallel(n_jobs=args.n_jobs, backend="loky", verbose=5)(
        delayed(score)(definition, i)
        for definition in definitions
        for i in range(len(intervals))
    )
    rows = [row for region_rows in nested for row in region_rows]
    output_dir = args.workspace / "data/by_benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "corigami_region_metrics.csv.gz"
    pd.DataFrame(rows).to_csv(output, index=False)
    pd.DataFrame(
        [
            {
                "benchmark": "corigami",
                "condition": "IMR90",
                "effective_resolution_bp": 8192,
                "primary_scc_h": 2,
                "scc_sensitivity_h": "1;2;5",
                "diagonal_offset": 2,
                "inverse_transform": "clip(expm1(x),0,None)",
                "primary_correlation": "insulation_pearson_window30_boundary_compute",
                "target_definition": definition,
                "n_regions": len(intervals),
            }
            for definition in definitions
        ]
    ).to_csv(args.workspace / "data/corigami_evaluation_parameters.csv", index=False)
    print(f"Saved {len(rows):,} rows to {output}")


if __name__ == "__main__":
    main()
