"""
Command-line interface for EpiFold training.
"""

from __future__ import annotations

import argparse


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _comma_separated_list(value: str) -> list[str]:
    """Parse a comma-separated string into a list of stripped strings."""
    return [x.strip() for x in value.split(",") if x.strip()]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the training argument parser."""
    p = argparse.ArgumentParser(
        description="Train an EpiFold chromatin-interaction model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- data ----
    data = p.add_argument_group("Data")
    data.add_argument(
        "--intervals_file",
        type=str,
        default=None,
        help="CSV of genomic intervals (chrom, start, end). "
        "If omitted, random sampling mode is used.",
    )
    data.add_argument(
        "--cool_files",
        type=_comma_separated_list,
        required=True,
        help="Comma-separated .mcool/.cool paths.",
    )
    data.add_argument(
        "--resolution",
        type=int,
        default=None,
        required=True,
        help="Hi-C bin resolution in bp.",
    )
    data.add_argument(
        "--balance",
        action="store_true",
        default=False,
        help="Use ICE-balanced Hi-C values.",
    )
    data.add_argument("--genome", type=str, default="hg38", help="Reference genome.")
    data.add_argument(
        "--window_size",
        type=int,
        default=None,
        required=True,
        help="Genomic window size in bp.",
    )
    data.add_argument(
        "--bw_files",
        type=_comma_separated_list,
        default=None,
        help="Comma-separated bigwig file paths.",
    )
    data.add_argument(
        "--bw_transforms",
        type=_comma_separated_list,
        default=None,
        help="Comma-separated transforms for bigwig signals.",
    )
    data.add_argument(
        "--cnv_file",
        type=str,
        default=None,
        help="ASCAT .seg.txt for CNV input channel.",
    )
    data.add_argument(
        "--cnv_log_transform",
        action="store_true",
        default=True,
        help="Apply log2(CN/2+1) to CNV values.",
    )
    data.add_argument(
        "--random_samples_per_epoch",
        type=int,
        default=None,
        help="Epoch size for random-mode training (required when "
        "--intervals_file is omitted).",
    )
    data.add_argument(
        "--random_nan_threshold",
        type=float,
        default=0.01,
        help="NaN-ratio threshold for random sampling.",
    )
    # ---- target ----
    target = p.add_argument_group("Target processing")
    target.add_argument(
        "--target_normalization",
        type=str,
        default="log2",
        choices=["log2", "akita", "orca", "corigami"],
        help="Contact-matrix normalization.",
    )
    target.add_argument(
        "--orca_expected_npy",
        type=_comma_separated_list,
        default=None,
        help="Comma-separated expected-values .npy for Orca.",
    )
    target.add_argument(
        "--orca_downsample_to",
        type=int,
        default=None,
        help="Downsample Orca target to this dimension.",
    )
    target.add_argument(
        "--corigami_output_size",
        type=int,
        default=None,
        help="Resize a C.Origami target to this square output dimension.",
    )
    target.add_argument(
        "--target_crop_size",
        type=int,
        default=0,
        help="Bins to crop from each matrix edge.",
    )
    target.add_argument(
        "--target_min_clip", type=float, default=None, help="Min value clip for target."
    )
    target.add_argument(
        "--target_max_clip", type=float, default=None, help="Max value clip for target."
    )
    target.add_argument(
        "--akita_clip",
        type=float,
        default=2.0,
        help="Symmetric clip for Akita log(O/E).",
    )
    target.add_argument(
        "--orca_aux_bed_file",
        type=str,
        default=None,
        help="BED file for Orca auxiliary 1D targets.",
    )
    target.add_argument(
        "--orca_aux_features_file",
        type=str,
        default=None,
        help="Features list file for Orca auxiliary 1D targets.",
    )

    # ---- splits ----
    splits = p.add_argument_group("Train / val / test splits")
    splits.add_argument(
        "--use_fold",
        type=str,
        default="fold0",
        help="Named fold (fold0–fold4) for chrom splits. "
        "Overridden by --val_chroms/--test_chroms.",
    )
    splits.add_argument(
        "--val_chroms",
        type=_comma_separated_list,
        default=None,
        help="Comma-separated validation chromosomes.",
    )
    splits.add_argument(
        "--test_chroms",
        type=_comma_separated_list,
        default=None,
        help="Comma-separated test chromosomes.",
    )

    # ---- augmentation ----
    aug = p.add_argument_group("Stochastic augmentation")
    aug.add_argument(
        "--rc_prob",
        type=float,
        default=0.0,
        help="Probability of reverse-complement per sample.",
    )
    aug.add_argument(
        "--shift_prob",
        type=float,
        default=0.0,
        help="Probability of random shift per sample.",
    )
    aug.add_argument(
        "--max_seq_shift", type=int, default=0, help="Maximum shift in bp."
    )

    # ---- model ----
    model = p.add_argument_group("Model")
    model.add_argument(
        "--model_params",
        type=str,
        default=None,
        help="YAML file to override default model params.",
    )
    model.add_argument(
        "--init_checkpoint",
        type=str,
        default=None,
        help=(
            "Initialize model weights from a Lightning checkpoint while "
            "starting a fresh optimizer and learning-rate schedule."
        ),
    )

    # ---- training ----
    train = p.add_argument_group("Training")
    train.add_argument("--batch_size", type=int, default=4)
    train.add_argument("--learning_rate", type=float, default=3e-4)
    train.add_argument("--weight_decay", type=float, default=0.01)
    train.add_argument("--gradient_clip_val", type=float, default=None)
    train.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="Gradient accumulation steps. >1 simulates larger batch sizes.",
    )
    train.add_argument(
        "--pearson_loss_weight",
        type=float,
        default=0.0,
        help="Weight for the auxiliary Pearson correlation loss. Set to 0 to disable.",
    )
    train.add_argument(
        "--signal_loss_weights",
        type=float,
        nargs=4,
        default=None,
        metavar=("W_LT5", "W_5_9", "W_10_19", "W_GE20"),
        help=(
            "Piecewise MSE weights for raw-contact bins <5, 5-9, 10-19, "
            "and >=20."
        ),
    )
    train.add_argument(
        "--hotspot_loss_weight",
        type=float,
        default=0.0,
        help=(
            "Weight for the auxiliary SmoothL1 hotspot loss. The supervised "
            "pixels are selected by --hotspot_mode. "
            "Set to 0 to disable."
        ),
    )
    train.add_argument(
        "--hotspot_quantile",
        type=float,
        default=0.95,
        help="Per-sample target quantile defining hotspot pixels.",
    )
    train.add_argument(
        "--hotspot_min_target",
        type=float,
        default=None,
        help=(
            "Optional absolute hotspot threshold in normalized target space. "
            "For log2(count+1), raw count 10 corresponds to 3.4594."
        ),
    )
    train.add_argument(
        "--hotspot_mode",
        choices=("quantile", "patch"),
        default="quantile",
        help=(
            "Hotspot detector used by the auxiliary loss. 'quantile' preserves "
            "the original per-pixel behavior; 'patch' detects compact enriched "
            "2D patches relative to their four cardinal 5x5 neighbors."
        ),
    )
    train.add_argument("--hotspot_patch_size", type=int, default=5)
    train.add_argument(
        "--hotspot_cardinal_enrichment",
        type=float,
        default=1.5,
        help="Patch mode: required center/four-cardinal-neighbor raw-count ratio.",
    )
    train.add_argument(
        "--hotspot_min_center_mean",
        type=float,
        default=10.0,
        help="Patch mode: minimum central 5x5 raw-count mean.",
    )
    train.add_argument("--hotspot_background_size", type=int, default=11)
    train.add_argument("--hotspot_min_pixels", type=int, default=3)
    train.add_argument("--hotspot_min_span", type=int, default=2)
    train.add_argument("--hotspot_donut_enrichment", type=float, default=0.5)
    train.add_argument("--hotspot_stripe_enrichment", type=float, default=0.25)
    train.add_argument("--max_epochs", type=int, default=200)
    train.add_argument(
        "--patience", type=int, default=15, help="Early-stopping patience (epochs)."
    )
    train.add_argument(
        "--warmup_epochs",
        type=int,
        default=5,
        help="Linear warmup epochs before cosine decay.",
    )
    train.add_argument(
        "--num_workers", type=int, default=10, help="DataLoader worker count."
    )
    train.add_argument(
        "--devices",
        type=str,
        default="auto",
        help="Comma-separated GPU IDs, 'cpu', or 'auto'.",
    )
    train.add_argument(
        "--precision",
        type=str,
        default="32-true",
        help="Precision mode for training (e.g. '32-true', 'bf16-mixed', '16-mixed', etc.).",
    )
    train.add_argument(
        "--compile",
        dest="compile_model",
        action="store_true",
        default=False,
        help="Compile the model forward pass with torch.compile.",
    )
    train.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )

    # ---- inter-chromosomal mode ----
    inter = p.add_argument_group("Inter-chromosomal mode")
    inter.add_argument(
        "--inter_mode",
        action="store_true",
        default=False,
        help="Enable inter-chromosomal prediction mode.",
    )
    inter.add_argument(
        "--inter_intervals_file",
        type=str,
        default=None,
        help="CSV with columns chrom1,start1,end1,chrom2,start2,end2. "
        "If omitted, random sampling mode is used for inter-chromosomal.",
    )
    inter.add_argument(
        "--inter_intervals_dir",
        type=str,
        default=None,
        help="Directory containing train.csv, val.csv, test.csv from "
        "preprocess_inter.py. Overrides --inter_intervals_file.",
    )
    inter.add_argument(
        "--inter_random_samples_per_epoch",
        type=int,
        default=None,
        help="Epoch size for inter-chromosomal random-mode training "
        "(required when --inter_intervals_file is omitted and --inter_mode is set).",
    )
    inter.add_argument(
        "--inter_samples_per_epoch",
        type=int,
        default=None,
        help=(
            "Virtual epoch size for fixed inter-chromosomal sampling. Required "
            "when --inter_hotspot_fraction is enabled; validation and test "
            "remain complete."
        ),
    )
    inter.add_argument(
        "--inter_hotspot_fraction",
        type=float,
        default=0.0,
        help=(
            "Training-only fraction of each virtual epoch drawn from windows "
            "with has_hotspot=1. Requires hotspot-annotated interval CSVs and "
            "--inter_samples_per_epoch."
        ),
    )
    inter.add_argument(
        "--inter_hard_negative_fraction",
        type=float,
        default=0.0,
        help=(
            "Training-only fraction drawn from high-layer windows without a "
            "hotspot. Remaining samples are layer-balanced background."
        ),
    )
    inter.add_argument(
        "--inter_hard_negative_min_layer",
        type=int,
        default=8,
        help="Minimum signal layer for a non-hotspot hard-negative window.",
    )
    inter.add_argument(
        "--inter_coordinate_jitter_bp",
        type=int,
        default=0,
        help=(
            "Training-only, bin-aligned independent coordinate jitter for "
            "each fixed inter-chromosomal window; inputs and target move together."
        ),
    )

    # ---- output ----
    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save models, logs, and predictions.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Log verbose information like random sampling intervals.",
    )

    return p


def parse_args() -> argparse.Namespace:
    """Parse and return CLI arguments."""
    return build_parser().parse_args()
