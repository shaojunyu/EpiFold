"""
Preprocessing script for inter-chromosomal EpiFold training.

Generates block-level intervals with signal strength and layer assignments,
split into train/val/test by chromosome pairs.

Usage::

    python scripts/preprocess_inter.py \\
        --cool_file data/sample.mcool \\
        --resolution 100000 \\
        --n_layers 10 \\
        --use_fold fold0 \\
        --output_dir manuscript/inter-chrom/intervals
"""

from __future__ import annotations

import argparse
import logging
import os
from collections import defaultdict

import cooler
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from epifold.utils import HG38_CHROM_SIZES, five_fold_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Preprocess inter-chromosomal intervals for EpiFold training.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--cool_file",
        type=str,
        required=True,
        help="Path to .mcool or .cool file.",
    )
    p.add_argument(
        "--resolution",
        type=int,
        default=100000,
        help="Hi-C bin resolution in bp.",
    )
    p.add_argument(
        "--block_size",
        type=int,
        default=10_000_000,
        help="Block size in bp for signal aggregation.",
    )
    p.add_argument(
        "--n_layers",
        type=int,
        default=10,
        help="Number of quantile-based signal layers.",
    )
    p.add_argument(
        "--use_fold",
        type=str,
        default="fold0",
        help="Cross-validation fold for train/val/test split. "
        "Overridden by --val_chroms/--test_chroms.",
    )
    p.add_argument(
        "--val_chroms",
        type=str,
        default=None,
        help="Comma-separated validation chromosomes (e.g. 'chr10,chr11'). "
        "Overrides --use_fold.",
    )
    p.add_argument(
        "--test_chroms",
        type=str,
        default=None,
        help="Comma-separated test chromosomes (e.g. 'chr1,chr2'). "
        "Overrides --use_fold.",
    )
    p.add_argument(
        "--only_autosomes",
        action="store_true",
        default=False,
        help="Exclude chrX and chrY.",
    )
    p.add_argument(
        "--chroms",
        type=str,
        default=None,
        help="Comma-separated subset of chromosomes to use "
        "(e.g. 'chr1,chr6,chr7,chr8,chr12'). When None, uses all "
        "autosomes or chrX/Y as per --only_autosomes. Useful for "
        "debugging and ablations with a small subset.",
    )
    p.add_argument(
        "--split_strategy",
        type=str,
        default="chrom",
        choices=["chrom", "region_random"],
        help="Split strategy. 'chrom' splits by chromosome pair membership "
        "(val/test chromosomes get all their pairs). 'region_random' "
        "shuffles all region pairs and slices into train/val/test by "
        "fraction, ignoring chromosome identity so train and val share the "
        "same chromosomes - only the region pairs differ.",
    )
    p.add_argument(
        "--train_frac",
        type=float,
        default=0.8,
        help="Train fraction for region_random split.",
    )
    p.add_argument(
        "--val_frac",
        type=float,
        default=0.1,
        help="Val fraction for region_random split. Test frac = 1 - train - val.",
    )
    p.add_argument(
        "--split_seed",
        type=int,
        default=42,
        help="Random seed for region_random split.",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for interval CSVs.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Signal computation
# ---------------------------------------------------------------------------


def compute_block_signals(
    clr: cooler.Cooler,
    block_size: int,
    resolution: int,
    chrom_names: list[str],
) -> pd.DataFrame:
    """Compute total signal for each inter-chromosomal 10Mb block pair.

    Near chromosome ends, the last block starts at (chrom_size - block_size)
    so it stays within bounds. This means the last two blocks may overlap.

    Returns DataFrame with columns:
        chrom1, start1, end1, chrom2, start2, end2, signal
    """
    chrom_sizes = {ch: int(clr.chromsizes[ch]) for ch in chrom_names}
    bins_per_block = block_size // resolution

    # Build bin table for fast lookup
    bins_df = clr.bins()[:]
    bin_chroms = bins_df["chrom"].astype(str).values
    bin_starts = bins_df["start"].values

    # Compute max block index per chromosome (so last block stays in bounds)
    # max_block_idx = (chrom_size - block_size) // block_size
    max_block_per_chrom = {
        ch: max(0, (sz - block_size) // block_size) for ch, sz in chrom_sizes.items()
    }

    # Assign each bin to a block, capping at max_block
    bin_blocks = np.zeros(len(bin_starts), dtype=np.int32)
    for ch in chrom_names:
        mask = bin_chroms == ch
        raw_blocks = bin_starts[mask] // block_size
        capped = np.minimum(raw_blocks, max_block_per_chrom[ch])
        bin_blocks[mask] = capped

    # Read all pixels
    logger.info("Reading pixels...")
    pixels = clr.pixels()[:]
    bin1 = pixels["bin1_id"].values
    bin2 = pixels["bin2_id"].values
    counts = pixels["count"].values
    del pixels

    # Map bins to chromosomes
    chrom1 = bin_chroms[bin1]
    chrom2 = bin_chroms[bin2]

    # Filter: inter-chromosomal only
    mask_inter = chrom1 != chrom2
    # Filter: both chromosomes in our list
    chrom_set = set(chrom_names)
    mask_chrom = np.array(
        [c1 in chrom_set and c2 in chrom_set for c1, c2 in zip(chrom1, chrom2)]
    )
    mask = mask_inter & mask_chrom

    bin1_m = bin1[mask]
    bin2_m = bin2[mask]
    counts_m = counts[mask]
    chrom1_m = chrom1[mask]
    chrom2_m = chrom2[mask]
    del bin1, bin2, counts, chrom1, chrom2

    logger.info(f"Inter-chromosomal pixels: {len(counts_m):,}")

    # Map bins to block indices
    block1 = bin_blocks[bin1_m]
    block2 = bin_blocks[bin2_m]

    # Aggregate by block pair
    logger.info("Aggregating signal per block pair...")
    block_signal = defaultdict(int)
    for c1, b1, c2, b2, cnt in zip(chrom1_m, block1, chrom2_m, block2, counts_m):
        # Canonical key: sorted by chrom then block
        if (c1, b1) <= (c2, b2):
            key = (c1, b1, c2, b2)
        else:
            key = (c2, b2, c1, b1)
        block_signal[key] += cnt

    # Convert to DataFrame
    rows = []
    for (c1, b1, c2, b2), signal in block_signal.items():
        s1 = int(b1) * block_size
        e1 = min(s1 + block_size, chrom_sizes[c1])
        s2 = int(b2) * block_size
        e2 = min(s2 + block_size, chrom_sizes[c2])
        rows.append(
            {
                "chrom1": c1,
                "start1": s1,
                "end1": e1,
                "chrom2": c2,
                "start2": s2,
                "end2": e2,
                "signal": signal,
            }
        )

    df = pd.DataFrame(rows)
    logger.info(f"Total block pairs with signal: {len(df):,}")
    return df


# ---------------------------------------------------------------------------
# Layer assignment
# ---------------------------------------------------------------------------


def assign_layers(df: pd.DataFrame, n_layers: int) -> pd.DataFrame:
    """Assign quantile-based signal layers (1 = weakest, n = strongest)."""
    df = df.copy()

    # Compute quantile edges
    quantiles = np.percentile(df["signal"], np.linspace(0, 100, n_layers + 1))
    # Ensure unique edges (handle ties)
    quantiles = np.unique(quantiles)
    if len(quantiles) < n_layers + 1:
        logger.warning(
            f"Only {len(quantiles)} unique quantile edges (requested {n_layers + 1}). "
            f"Using fewer layers."
        )

    # Assign layers (1-indexed: 1=weakest, n_layers=strongest)
    df["layer"] = np.digitize(df["signal"], quantiles[1:-1]) + 1
    df["layer"] = df["layer"].clip(1, len(quantiles) - 1)

    # Log layer statistics
    logger.info(f"\nSignal layers ({len(quantiles) - 1} layers):")
    for layer in sorted(df["layer"].unique()):
        subset = df[df["layer"] == layer]
        logger.info(
            f"  Layer {layer:>2}: {len(subset):>5} blocks, "
            f"signal [{subset['signal'].min():>8,} - {subset['signal'].max():>8,}], "
            f"median={subset['signal'].median():>8,.0f}"
        )

    return df


# ---------------------------------------------------------------------------
# Train / val / test split
# ---------------------------------------------------------------------------


def assign_splits(
    df: pd.DataFrame,
    val_chroms: list[str],
    test_chroms: list[str],
) -> pd.DataFrame:
    """Assign train/val/test split based on chromosome pairs.

    Rules:
    - val: either chromosome in val_chroms
    - test: either chromosome in test_chroms, neither in val_chroms
    - train: neither chromosome in val_chroms or test_chroms
    """
    df = df.copy()

    def get_split(row):
        c1, c2 = row["chrom1"], row["chrom2"]
        if c1 in val_chroms or c2 in val_chroms:
            return "val"
        if c1 in test_chroms or c2 in test_chroms:
            return "test"
        return "train"

    df["split"] = df.apply(get_split, axis=1)

    _log_split_stats(df)
    return df


def assign_splits_region_random(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    seed: int,
) -> pd.DataFrame:
    """Shuffle all region pairs and slice into train/val/test by fraction.

    Splitting is *stratified* by `layer` if available, so that each signal
    tier is represented in val/test proportionally. This avoids the
    chromosome-pair split's generalisation problem where val/test share no
    chromosomes with train. Under region_random, train and val/test see the
    same chromosomes but different region pairs.
    """
    df = df.copy()
    test_frac = 1.0 - train_frac - val_frac
    if test_frac <= 0:
        raise ValueError(
            f"train_frac + val_frac must be < 1; got {train_frac + val_frac}"
        )

    rng = np.random.default_rng(seed)

    def _split_block(block: pd.DataFrame) -> pd.DataFrame:
        idx = np.array(block.index)
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        train_idx = idx[:n_train]
        val_idx = idx[n_train : n_train + n_val]
        test_idx = idx[n_train + n_val :]
        out = pd.Series("train", index=block.index)
        out.loc[val_idx] = "val"
        out.loc[test_idx] = "test"
        return out

    if "layer" in df.columns:
        parts = []
        for _, group in df.groupby("layer", sort=True):
            parts.append(_split_block(group))
        df["split"] = pd.concat(parts).sort_index()
    else:
        df["split"] = _split_block(df)

    logger.info(
        f"region_random split: train_frac={train_frac}, val_frac={val_frac}, "
        f"test_frac={test_frac:.4f}, seed={seed}, stratified={'layer' in df.columns}"
    )
    _log_split_stats(df)
    return df


def _log_split_stats(df: pd.DataFrame) -> None:
    for split in ["train", "val", "test"]:
        subset = df[df["split"] == split]
        n_chrom_pairs = len(subset.groupby(["chrom1", "chrom2"]).size())
        logger.info(
            f"  {split:>5}: {len(subset):>6} blocks, "
            f"{n_chrom_pairs:>3} chromosome pairs"
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    # Open cooler
    if args.cool_file.endswith(".mcool"):
        clr = cooler.Cooler(f"{args.cool_file}::resolutions/{args.resolution}")
    else:
        clr = cooler.Cooler(args.cool_file)

    # Determine chromosomes
    chrom_names = list(HG38_CHROM_SIZES.keys())
    if args.only_autosomes:
        chrom_names = [c for c in chrom_names if c not in ("chrX", "chrY")]
    if args.chroms is not None:
        wanted = [c.strip() for c in args.chroms.split(",") if c.strip()]
        wanted = [c if c.startswith("chr") else f"chr{c}" for c in wanted]
        chrom_names = [c for c in chrom_names if c in wanted]
        if not chrom_names:
            raise ValueError(f"No chromosomes from --chroms={args.chroms} found")

    logger.info(f"Chromosomes: {len(chrom_names)}")
    logger.info(f"Resolution: {args.resolution}")
    logger.info(f"Block size: {args.block_size:,} bp")
    logger.info(f"Layers: {args.n_layers}")

    # Compute block signals
    df = compute_block_signals(clr, args.block_size, args.resolution, chrom_names)

    # Assign layers
    df = assign_layers(df, args.n_layers)

    # Get fold config or manual chroms
    if args.split_strategy == "region_random":
        logger.info(f"\nSplit strategy: region_random")
        logger.info(f"  train_frac: {args.train_frac}")
        logger.info(f"  val_frac: {args.val_frac}")
        logger.info(f"  seed: {args.split_seed}")
        df = assign_splits_region_random(
            df, args.train_frac, args.val_frac, args.split_seed
        )
    else:
        if args.val_chroms is not None and args.test_chroms is not None:
            val_chroms = [c.strip() for c in args.val_chroms.split(",") if c.strip()]
            test_chroms = [c.strip() for c in args.test_chroms.split(",") if c.strip()]
            logger.info(f"\nManual chromosome split:")
        else:
            fold_cfg = five_fold_config(args.use_fold)
            val_chroms = fold_cfg["val_chroms"]
            test_chroms = fold_cfg["test_chroms"]
            logger.info(f"\nFold: {args.use_fold}")
        logger.info(f"  val_chroms: {val_chroms}")
        logger.info(f"  test_chroms: {test_chroms}")
        # Assign splits
        df = assign_splits(df, val_chroms, test_chroms)

    # Save
    os.makedirs(args.output_dir, exist_ok=True)

    # Save full signal map
    full_path = os.path.join(args.output_dir, "block_signals.csv")
    df.to_csv(full_path, index=False)
    logger.info(f"\nSaved full signal map: {full_path}")

    # Save per-split CSVs
    for split in ["train", "val", "test"]:
        split_df = df[df["split"] == split].reset_index(drop=True)
        split_path = os.path.join(args.output_dir, f"{split}.csv")
        split_df.to_csv(split_path, index=False)
        logger.info(f"Saved {split}: {split_path} ({len(split_df)} rows)")

    # Save args
    import yaml

    args_path = os.path.join(args.output_dir, "args.yaml")
    with open(args_path, "w") as f:
        yaml.dump(vars(args), f, default_flow_style=False)
    logger.info(f"Saved args: {args_path}")

    logger.info("Done.")


if __name__ == "__main__":
    main()
