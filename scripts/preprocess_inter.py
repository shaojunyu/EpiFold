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
from joblib import Parallel, delayed
from scipy.ndimage import maximum_filter, uniform_filter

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
    p.add_argument(
        "--detect_hotspots",
        action="store_true",
        help="Detect compact 5x5 hotspots after generating interval splits.",
    )
    p.add_argument("--hotspot_patch_size", type=int, default=5)
    p.add_argument(
        "--hotspot_cardinal_enrichment",
        type=float,
        default=1.5,
        help="Required center/background ratio for all four cardinal 5x5 neighbors.",
    )
    p.add_argument(
        "--hotspot_min_raw_count",
        type=float,
        default=10.0,
        help="Raw-count threshold used to require a compact high-signal patch.",
    )
    p.add_argument(
        "--hotspot_min_center_mean",
        type=float,
        default=10.0,
        help="Minimum raw-count mean for the central 5x5 patch.",
    )
    p.add_argument("--hotspot_min_pixels", type=int, default=3)
    p.add_argument("--hotspot_min_span", type=int, default=2)
    p.add_argument(
        "--hotspot_n_jobs",
        type=int,
        default=1,
        help="Number of joblib workers for hotspot detection.",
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

    # Read all pixels.  This is the only full-cooler pass.  Keep chromosome
    # and block labels numeric so the subsequent aggregation stays vectorized
    # even for whole-autosome scans (the previous Python defaultdict loop was
    # prohibitively slow on tens of millions of pixels).
    logger.info("Reading pixels...")
    pixels = clr.pixels()[:]
    bin1 = pixels["bin1_id"].values
    bin2 = pixels["bin2_id"].values
    counts = pixels["count"].values.astype(np.float64, copy=False)
    del pixels

    chrom_code = np.full(len(bin_chroms), -1, dtype=np.int16)
    for code, chrom in enumerate(chrom_names):
        chrom_code[bin_chroms == chrom] = code
    chrom1_code = chrom_code[bin1]
    chrom2_code = chrom_code[bin2]
    mask = (
        (chrom1_code >= 0)
        & (chrom2_code >= 0)
        & (chrom1_code != chrom2_code)
    )
    c1 = chrom1_code[mask].astype(np.int64, copy=False)
    c2 = chrom2_code[mask].astype(np.int64, copy=False)
    b1 = bin_blocks[bin1[mask]].astype(np.int64, copy=False)
    b2 = bin_blocks[bin2[mask]].astype(np.int64, copy=False)
    counts_m = counts[mask]
    del bin1, bin2, counts, chrom1_code, chrom2_code, chrom_code

    logger.info(f"Inter-chromosomal pixels: {len(counts_m):,}")
    logger.info("Aggregating signal per block pair (vectorized)...")
    swap = (c1 > c2) | ((c1 == c2) & (b1 > b2))
    c1, c2 = np.where(swap, c2, c1), np.where(swap, c1, c2)
    b1, b2 = np.where(swap, b2, b1), np.where(swap, b1, b2)
    stride = max(max_block_per_chrom.values()) + 1
    n_chroms = len(chrom_names)
    keys = (((c1 * stride + b1) * n_chroms + c2) * stride + b2).astype(np.int64)
    sums = np.bincount(keys, weights=counts_m)
    nonzero = np.flatnonzero(sums)
    b2_out = nonzero % stride
    tmp = nonzero // stride
    c2_out = tmp % n_chroms
    tmp //= n_chroms
    b1_out = tmp % stride
    c1_out = tmp // stride
    rows = []
    for c1_idx, b1_idx, c2_idx, b2_idx, signal in zip(
        c1_out, b1_out, c2_out, b2_out, sums[nonzero]
    ):
        c1_name, c2_name = chrom_names[int(c1_idx)], chrom_names[int(c2_idx)]
        s1, s2 = int(b1_idx) * block_size, int(b2_idx) * block_size
        rows.append({
            "chrom1": c1_name, "start1": s1, "end1": min(s1 + block_size, chrom_sizes[c1_name]),
            "chrom2": c2_name, "start2": s2, "end2": min(s2 + block_size, chrom_sizes[c2_name]),
            "signal": int(round(signal)),
        })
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
# Compact hotspot detection
# ---------------------------------------------------------------------------


def detect_cardinal_hotspots(
    cool_uri: str,
    intervals: pd.DataFrame,
    resolution: int,
    patch_size: int = 5,
    cardinal_enrichment: float = 1.5,
    min_raw_count: float = 10.0,
    min_center_mean: float = 10.0,
    min_pixels: int = 3,
    min_span: int = 2,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Find compact 5x5 hotspots relative to four cardinal neighbors.

    A candidate's raw-count mean in the central 5x5 patch must be at least
    ``cardinal_enrichment`` times the mean of *each* immediately adjacent
    5x5 patch (up, down, left and right).  A local maximum filter retains one
    representative per nearby hotspot.  Minimum raw-signal requirements avoid
    treating weak sampling noise as a hotspot.
    """
    if patch_size < 3 or patch_size % 2 == 0:
        raise ValueError("hotspot_patch_size must be an odd integer >= 3")
    if cardinal_enrichment <= 1:
        raise ValueError("hotspot_cardinal_enrichment must be > 1")

    required = {"chrom1", "start1", "end1", "chrom2", "start2", "end2"}
    missing = required.difference(intervals.columns)
    if missing:
        raise ValueError(f"Intervals missing columns: {sorted(missing)}")

    def _scan_interval(row: dict) -> list[dict]:
        clr = cooler.Cooler(cool_uri)
        raw = clr.matrix(balance=False).fetch(
            f"{row['chrom1']}:{row['start1']}-{row['end1']}",
            f"{row['chrom2']}:{row['start2']}-{row['end2']}",
        ).astype(np.float32)
        context = patch_size * 3
        if raw.shape[0] < context or raw.shape[1] < context:
            return []

        mean = uniform_filter(raw, size=patch_size, mode="nearest")
        strong = raw >= min_raw_count
        strong_count = np.rint(
            uniform_filter(strong.astype(np.float32), size=patch_size, mode="nearest")
            * patch_size**2
        ).astype(np.int16)
        half_context = context // 2
        core = mean[half_context:-half_context, half_context:-half_context]
        cardinal = (
            mean[
                half_context - patch_size : -half_context - patch_size,
                half_context:-half_context,
            ],
            mean[
                half_context + patch_size : raw.shape[0] - half_context + patch_size,
                half_context:-half_context,
            ],
            mean[
                half_context:-half_context,
                half_context - patch_size : -half_context - patch_size,
            ],
            mean[
                half_context:-half_context,
                half_context + patch_size : raw.shape[1] - half_context + patch_size,
            ],
        )
        max_cardinal = np.maximum.reduce(cardinal)
        ratio = core / np.maximum(max_cardinal, 1e-6)
        candidate = (
            (core >= min_center_mean)
            & (ratio >= cardinal_enrichment)
            & (strong_count[half_context:-half_context, half_context:-half_context] >= min_pixels)
        )
        # One candidate per local 11x11 neighborhood when patch_size=5.
        nms_size = patch_size * 2 + 1
        local_max = ratio >= maximum_filter(ratio, size=nms_size, mode="nearest")
        ys, xs = np.where(candidate & local_max)
        hits = []
        for y0, x0 in zip(ys, xs):
            y, x = int(y0 + half_context), int(x0 + half_context)
            patch = raw[y - patch_size // 2 : y + patch_size // 2 + 1,
                        x - patch_size // 2 : x + patch_size // 2 + 1]
            patch_strong = patch >= min_raw_count
            if (
                patch_strong.any(axis=1).sum() < min_span
                or patch_strong.any(axis=0).sum() < min_span
            ):
                continue
            hit = {
                key: row[key]
                for key in ("chrom1", "start1", "end1", "chrom2", "start2", "end2", "split")
                if key in row
            }
            hit.update(
                hotspot_row_bp=int(row["start1"] + y * resolution),
                hotspot_col_bp=int(row["start2"] + x * resolution),
                cardinal_ratio=float(ratio[y0, x0]),
                center_mean_raw_5x5=float(core[y0, x0]),
                max_cardinal_mean_raw_5x5=float(max_cardinal[y0, x0]),
                max_raw_5x5=int(patch.max()),
                n_raw_ge_threshold_5x5=int(patch_strong.sum()),
            )
            hits.append(hit)
        return hits

    records = intervals.to_dict("records")
    chunks = Parallel(n_jobs=n_jobs, backend="loky", batch_size=8)(
        delayed(_scan_interval)(row) for row in records
    )
    columns = [
        "chrom1", "start1", "end1", "chrom2", "start2", "end2", "split",
        "hotspot_row_bp", "hotspot_col_bp", "cardinal_ratio",
        "center_mean_raw_5x5", "max_cardinal_mean_raw_5x5", "max_raw_5x5",
        "n_raw_ge_threshold_5x5",
    ]
    return pd.DataFrame([hit for chunk in chunks for hit in chunk], columns=columns)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = parse_args()

    # Open cooler
    cool_uri = (
        f"{args.cool_file}::resolutions/{args.resolution}"
        if args.cool_file.endswith(".mcool")
        else args.cool_file
    )
    clr = cooler.Cooler(cool_uri)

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

    if args.detect_hotspots:
        logger.info(
            "Detecting 5x5 hotspots: center >= %.3gx each cardinal neighbor; "
            "min center mean %.3g; min raw count %.3g; workers=%d",
            args.hotspot_cardinal_enrichment,
            args.hotspot_min_center_mean,
            args.hotspot_min_raw_count,
            args.hotspot_n_jobs,
        )
        hotspots = detect_cardinal_hotspots(
            cool_uri=cool_uri,
            intervals=df,
            resolution=args.resolution,
            patch_size=args.hotspot_patch_size,
            cardinal_enrichment=args.hotspot_cardinal_enrichment,
            min_raw_count=args.hotspot_min_raw_count,
            min_center_mean=args.hotspot_min_center_mean,
            min_pixels=args.hotspot_min_pixels,
            min_span=args.hotspot_min_span,
            n_jobs=args.hotspot_n_jobs,
        )
        hotspots = hotspots.sort_values(
            ["split", "cardinal_ratio"], ascending=[True, False]
        ).reset_index(drop=True)
        hotspots_path = os.path.join(args.output_dir, "hotspots_5x5_cardinal.csv")
        hotspots.to_csv(hotspots_path, index=False)
        interval_keys = ["chrom1", "start1", "end1", "chrom2", "start2", "end2", "split"]
        interval_summary = (
            hotspots.groupby(interval_keys, as_index=False)
            .agg(
                n_hotspots=("cardinal_ratio", "size"),
                best_cardinal_ratio=("cardinal_ratio", "max"),
                center_mean_raw_5x5=("center_mean_raw_5x5", "max"),
                max_raw_5x5=("max_raw_5x5", "max"),
            )
            .sort_values(["split", "best_cardinal_ratio"], ascending=[True, False])
        )
        interval_summary.to_csv(
            os.path.join(args.output_dir, "hotspots_5x5_cardinal_interval_summary.csv"),
            index=False,
        )
        hotspot_summary = pd.concat(
            [
                hotspots.groupby("split").size().rename("n_hotspots"),
                interval_summary.groupby("split")
                .size()
                .rename("n_intervals_with_hotspot"),
            ],
            axis=1,
        ).reindex(["train", "val", "test"]).fillna(0).astype(int).reset_index()
        hotspot_summary.to_csv(
            os.path.join(args.output_dir, "hotspots_5x5_cardinal_summary.csv"), index=False
        )

        centers = hotspots.assign(
            hotspot_center_bp=(
                hotspots["hotspot_row_bp"].astype(int).astype(str)
                + ":"
                + hotspots["hotspot_col_bp"].astype(int).astype(str)
            )
        )
        center_strings = (
            centers.sort_values("cardinal_ratio", ascending=False)
            .groupby(interval_keys, as_index=False)
            .agg(hotspot_centers_bp=("hotspot_center_bp", ";".join))
        )
        annotations = interval_summary.merge(center_strings, on=interval_keys, how="left").rename(
            columns={
                "n_hotspots": "hotspot_count",
                "best_cardinal_ratio": "hotspot_best_cardinal_ratio",
                "center_mean_raw_5x5": "hotspot_best_center_mean_raw_5x5",
                "max_raw_5x5": "hotspot_max_raw_5x5",
            }
        )
        df = df.merge(annotations, on=interval_keys, how="left")
        df["hotspot_count"] = df["hotspot_count"].fillna(0).astype(int)
        df["has_hotspot"] = (df["hotspot_count"] > 0).astype(int)
        for column in (
            "hotspot_best_cardinal_ratio",
            "hotspot_best_center_mean_raw_5x5",
            "hotspot_max_raw_5x5",
        ):
            df[column] = df[column].fillna(0)
        df["hotspot_centers_bp"] = df["hotspot_centers_bp"].fillna("")
        logger.info("Saved hotspots: %s (%d total)", hotspots_path, len(hotspots))
        logger.info("%s", hotspot_summary.to_string(index=False))

    # Save per-split CSVs. With --detect_hotspots these files carry the
    # per-window annotations needed by downstream mixed sampling.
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
