"""Benchmark EpiFold predictions against existing Akita predictions and targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import pearsonr

from epifold.metrics import calculate_scc
from epifold.utils import upper_triu2mat

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
MATRIX_SIZE = 448
DIAGONAL_OFFSET = 2
TRIU = np.triu_indices(MATRIX_SIZE, DIAGONAL_OFFSET)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--akita-dir", type=Path, default=RESULTS_DIR / "akita_pred")
    parser.add_argument(
        "--sequence-dir", type=Path, default=RESULTS_DIR / "epifold_sequence_1m"
    )
    parser.add_argument(
        "--hff-epi-dir", type=Path, default=RESULTS_DIR / "epifold_epi_hff_1m"
    )
    parser.add_argument("--h1esc-epi-dir", type=Path)
    parser.add_argument(
        "--summary-output", type=Path, default=RESULTS_DIR / "metrics_summary.csv"
    )
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def as_matrix(vector: np.ndarray) -> np.ndarray:
    return upper_triu2mat(vector, MATRIX_SIZE, DIAGONAL_OFFSET)


def scc(prediction: np.ndarray, target: np.ndarray) -> float:
    prediction = prediction.copy()
    target = target.copy()
    for offset in range(-DIAGONAL_OFFSET + 1, DIAGONAL_OFFSET):
        row, col = np.diag_indices_from(prediction)
        if offset >= 0:
            row, col = row[: MATRIX_SIZE - offset], col[offset:]
        else:
            row, col = row[-offset:], col[: MATRIX_SIZE + offset]
        prediction[row, col] = np.nan
        target[row, col] = np.nan
    prediction = np.nan_to_num(np.exp(prediction), nan=0.0)
    target = np.nan_to_num(np.exp(target), nan=0.0)
    return float(calculate_scc(prediction, target, normalize=False, h=5))


def score_dense(dense: np.ndarray, target_vector: np.ndarray) -> tuple[float, float]:
    target_matrix = as_matrix(target_vector)
    pearson = pearsonr(dense[TRIU], target_vector).statistic
    return float(pearson), scc(dense, target_matrix)


def score_akita(pred_vector: np.ndarray, target_vector: np.ndarray) -> tuple[float, float]:
    pearson = pearsonr(pred_vector, target_vector).statistic
    return float(pearson), scc(as_matrix(pred_vector), as_matrix(target_vector))


def load_epifold(path: Path) -> tuple[np.ndarray, pd.DataFrame]:
    predictions = np.load(path / "pred.npy", mmap_mode="r")
    regions = pd.read_csv(path / "regions.csv")
    if len(predictions) != len(regions):
        raise ValueError(f"Prediction/region count differs in {path}.")
    return predictions, regions


def score_model(
    name: str,
    predictions: np.ndarray,
    regions: pd.DataFrame,
    epifold_channel: int,
    akita_channel: int,
    akita_pred: np.ndarray,
    akita_target: np.ndarray,
    n_jobs: int,
    limit: int | None,
    output_dir: Path,
) -> dict[str, str | int | float]:
    if limit is not None:
        predictions = predictions[:limit]
        regions = regions.iloc[:limit].copy()
    test_indices = regions["akita_test_index"].to_numpy(dtype=int)
    if (test_indices < 0).any() or (test_indices >= len(akita_target)).any():
        raise ValueError(f"{name} contains invalid akita_test_index values.")

    def score_one(local_index: int) -> tuple[float, float, float, float]:
        akita_index = test_indices[local_index]
        target_vector = akita_target[akita_index, :, akita_channel]
        akita_scores = score_akita(
            akita_pred[akita_index, :, akita_channel], target_vector
        )
        epifold_scores = score_dense(
            predictions[local_index, epifold_channel], target_vector
        )
        return *akita_scores, *epifold_scores

    scores = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(score_one)(index) for index in range(len(regions))
    )
    result = regions.copy()
    result[["akita_pearsonr", "akita_scc", "epifold_pearsonr", "epifold_scc"]] = scores
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "vs_akita.csv", index=False)
    summary = {
        "model": name,
        "n_regions": len(result),
        "akita_pearsonr": result.akita_pearsonr.mean(),
        "akita_scc": result.akita_scc.mean(),
        "epifold_pearsonr": result.epifold_pearsonr.mean(),
        "epifold_scc": result.epifold_scc.mean(),
    }
    summary["pearsonr_improvement_pct"] = (
        summary["epifold_pearsonr"] / summary["akita_pearsonr"] - 1
    ) * 100
    summary["scc_improvement_pct"] = (
        summary["epifold_scc"] / summary["akita_scc"] - 1
    ) * 100
    print(
        f"{name}: n={len(result):,}, "
        f"Akita Pearson={summary['akita_pearsonr']:.4f}, SCC={summary['akita_scc']:.4f}; "
        f"EpiFold Pearson={summary['epifold_pearsonr']:.4f}, "
        f"SCC={summary['epifold_scc']:.4f}"
    )
    return summary


def main() -> None:
    args = parse_args()
    akita_pred = np.load(args.akita_dir / "akita_test_pred.npy", mmap_mode="r")
    akita_target = np.load(args.akita_dir / "akita_test_target.npy", mmap_mode="r")

    summaries = []
    sequence_pred, sequence_regions = load_epifold(args.sequence_dir)
    for channel, cell_type in enumerate(("HFF", "H1ESC")):
        summaries.append(
            score_model(
                f"sequence_1m_{cell_type}",
                sequence_pred,
                sequence_regions,
                channel,
                channel,
                akita_pred,
                akita_target,
                args.n_jobs,
                args.limit,
                args.sequence_dir / cell_type,
            )
        )

    for cell_type, epi_dir, akita_channel in (
        ("HFF", args.hff_epi_dir, 0),
        ("H1ESC", args.h1esc_epi_dir, 1),
    ):
        if epi_dir is None:
            continue
        epi_pred, epi_regions = load_epifold(epi_dir)
        summaries.append(
            score_model(
                f"epi_1m_{cell_type}",
                epi_pred,
                epi_regions,
                0,
                akita_channel,
                akita_pred,
                akita_target,
                args.n_jobs,
                args.limit,
                epi_dir,
            )
        )

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(args.summary_output, index=False)
    print(f"Saved summary to {args.summary_output}")


if __name__ == "__main__":
    main()
