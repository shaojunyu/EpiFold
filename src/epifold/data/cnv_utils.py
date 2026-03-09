"""
Utilities for loading and querying CNV (Copy Number Variation) segment data
from TCGA ASCAT WGS CNV calls.

File format (tab-separated):
    GDC_Aliquot  Chromosome  Start  End  Copy_Number  Major_Copy_Number  Minor_Copy_Number
"""

import numpy as np
import pandas as pd
from typing import Optional


def load_cnv_segments(seg_file: str) -> pd.DataFrame:
    """
    Load CNV segment data from an ASCAT .seg.txt file.

    Args:
        seg_file: Path to the .seg.txt file.

    Returns:
        DataFrame with columns: Chromosome, Start, End, Copy_Number
        sorted by Chromosome and Start position.
    """
    df = pd.read_csv(seg_file, sep="\t")
    # Keep only the columns we need
    df = df[["Chromosome", "Start", "End", "Copy_Number"]].copy()
    df = df.sort_values(["Chromosome", "Start"]).reset_index(drop=True)
    return df


def get_cnv_track(
    cnv_df: pd.DataFrame,
    chrom: str,
    start: int,
    end: int,
    default_copy_number: int = 2,
) -> np.ndarray:
    """
    Generate a per-base copy number track for a genomic region.

    For each base position in [start, end), assigns the Copy_Number from the
    overlapping CNV segment. Positions not covered by any segment are assigned
    the default_copy_number (diploid = 2).

    Args:
        cnv_df: DataFrame from load_cnv_segments().
        chrom: Chromosome name (e.g. 'chr1').
        start: Start position (0-based, inclusive).
        end: End position (0-based, exclusive).
        default_copy_number: Copy number for uncovered regions (default: 2).

    Returns:
        1D numpy array of shape (end - start,) with integer copy number values.
    """
    length = end - start
    track = np.full(length, default_copy_number, dtype=np.float32)

    # Filter to segments on this chromosome that overlap the query region
    chrom_df = cnv_df[(cnv_df["Chromosome"] == chrom)]
    if chrom_df.empty:
        return track

    # Only keep segments that overlap [start, end)
    overlapping = chrom_df[(chrom_df["End"] > start) & (chrom_df["Start"] < end)]

    for _, row in overlapping.iterrows():
        seg_start = max(int(row["Start"]), start) - start
        seg_end = min(int(row["End"]), end) - start
        track[seg_start:seg_end] = row["Copy_Number"]

    return track
