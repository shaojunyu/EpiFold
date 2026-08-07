"""Plot Akita and EpiFold predictions on aligned benchmark regions."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from epifold.utils import upper_triu2mat

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "plots")
    parser.add_argument(
        "--sequence-dir", type=Path, default=RESULTS_DIR / "epifold_sequence_1m"
    )
    parser.add_argument(
        "--epi-dir", type=Path, default=RESULTS_DIR / "epifold_epi_1m"
    )
    return parser.parse_args()


def load_epifold(path: Path) -> tuple[np.ndarray, dict[int, int]]:
    predictions = np.load(path / "pred.npy", mmap_mode="r")
    regions = pd.read_csv(path / "regions.csv")
    if len(predictions) != len(regions):
        raise ValueError(f"Prediction/region count differs in {path}.")
    lookup = dict(zip(regions.akita_test_index, range(len(regions))))
    return predictions, lookup


def main() -> None:
    args = parse_args()
    akita_dir = RESULTS_DIR / "akita_pred"
    akita_pred = np.load(akita_dir / "akita_test_pred.npy", mmap_mode="r")
    akita_target = np.load(akita_dir / "akita_test_target.npy", mmap_mode="r")

    sequence_pred, sequence_lookup = load_epifold(args.sequence_dir)
    epi_pred, epi_lookup = load_epifold(args.epi_dir)
    shared_indices = sorted(set(sequence_lookup) & set(epi_lookup))
    if args.n > len(shared_indices):
        raise ValueError(
            f"Requested {args.n} examples but only {len(shared_indices)} are shared."
        )
    rng = np.random.default_rng(args.seed)
    selected = rng.choice(shared_indices, size=args.n, replace=False)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for test_index in selected:
        figure, axes = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True)
        for channel, cell_type in enumerate(("HFF", "H1ESC")):
            matrices = (
                upper_triu2mat(akita_target[test_index, :, channel], 448, 2),
                upper_triu2mat(akita_pred[test_index, :, channel], 448, 2),
                sequence_pred[sequence_lookup[test_index], channel],
                epi_pred[epi_lookup[test_index], channel],
            )
            for column, (matrix, title) in enumerate(
                zip(matrices, ("Target", "Akita", "EpiFold sequence", "EpiFold + epi"))
            ):
                axes[channel, column].imshow(
                    matrix, cmap="RdBu_r", vmin=-2, vmax=2, aspect="equal"
                )
                axes[channel, column].set_title(f"{cell_type}: {title}", fontsize=9)
                axes[channel, column].set_xticks([])
                axes[channel, column].set_yticks([])
        figure.savefig(args.output_dir / f"akita_test_{test_index}.png", dpi=180)
        plt.close(figure)
    print(f"Saved {args.n} figures to {args.output_dir}")


if __name__ == "__main__":
    main()
