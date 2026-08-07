"""Prepare fixed EpiFold intervals from Akita's tracked sequence splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
AKITA_WINDOW = 1_048_576


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequences-bed", type=Path, default=SCRIPT_DIR / "sequences.bed"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "tmp/akita/epifold_intervals"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    intervals = pd.read_csv(
        args.sequences_bed,
        sep="\t",
        header=None,
        names=["chrom", "start", "end", "split"],
    )
    lengths = intervals["end"] - intervals["start"]
    if not (lengths == AKITA_WINDOW).all():
        raise ValueError(f"Akita intervals must all be {AKITA_WINDOW} bp.")

    intervals.insert(0, "akita_index", range(len(intervals)))
    intervals.insert(1, "akita_test_index", -1)
    test_mask = intervals["split"] == "test"
    intervals.loc[test_mask, "akita_test_index"] = range(test_mask.sum())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "same_input_1m.csv"
    intervals.to_csv(output_path, index=False)
    print(f"Wrote {len(intervals):,} intervals to {output_path}")


if __name__ == "__main__":
    main()
