"""Prepare the frozen common-region sets for long-context Figure 1 models."""

from pathlib import Path

import pandas as pd

from epifold.utils import HG38_CHROM_SIZES


def main() -> None:
    root = Path.cwd()
    workspace = root / "tmp/fig1_benchmark"
    output_dir = workspace / "targets"
    output_dir.mkdir(parents=True, exist_ok=True)

    orca = pd.read_csv(
        root / "manuscript/benchmark/orca/results/epifold_4m_hff/intervals.csv"
    )
    if len(orca) != 1004 or orca.original_idx.nunique() != 1004:
        raise ValueError("Expected the frozen 1,004-region Orca common set")
    orca.to_csv(output_dir / "orca_common_4m_intervals.csv", index=False)

    corigami_all = pd.read_csv(
        root / "manuscript/benchmark/corigami/IMR90_intervals.csv"
    )
    corigami_all = corigami_all.loc[
        corigami_all.chrom == "chr15"
    ].reset_index(drop=True)
    long_rows = []
    matched_rows = []
    window = 8_388_608
    for original_idx, row in corigami_all.iterrows():
        center = (int(row.start) + int(row.end)) // 2
        start = center - window // 2
        end = start + window
        if start < 0 or end > HG38_CHROM_SIZES[row.chrom]:
            continue
        base = row.to_dict()
        base["original_idx"] = original_idx
        matched_rows.append(base)
        long_rows.append(
            {
                "chrom": row.chrom,
                "start": start,
                "end": end,
                "center_2m_start": int(row.start),
                "center_2m_end": int(row.end),
                "original_idx": original_idx,
                "diag_NA_rate": row.diag_NA_rate,
            }
        )
    if len(long_rows) != 310:
        raise ValueError(f"Expected 310 C.Origami common regions, got {len(long_rows)}")
    pd.DataFrame(matched_rows).to_csv(
        output_dir / "corigami_common_2m_intervals.csv", index=False
    )
    pd.DataFrame(long_rows).to_csv(
        output_dir / "corigami_common_8m_intervals.csv", index=False
    )
    print("Prepared Orca n=1,004 and C.Origami n=310 common-region sets")


if __name__ == "__main__":
    main()
