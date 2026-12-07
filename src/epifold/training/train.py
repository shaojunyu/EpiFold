"""
EpiFold training entry point.

Usage::

    python -m epifold.training.train \\
        --intervals_file data/intervals.csv \\
        --cool_files data/sample.mcool \\
        --resolution 4000 --window_size 1000000 \\
        --output_dir output/run1
"""

from __future__ import annotations

import logging
import os
import shutil
import sys
from argparse import Namespace

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import yaml

import epifold.lighting
from epifold.data.dataset import ChromatinInteractionDataset, InterChromDataset
from epifold.data.sources import (
    BigWigFeatureSource,
    CNVFeatureSource,
    CoolFeatureSource,
    GenomicFeatureSource,
    InterCoolFeatureSource,
    OrcaAuxFeatureSource,
    SequenceFeatureSource,
)
from epifold.training.cli import parse_args
from epifold.utils import HG38_CHROM_SIZES, five_fold_config
from pytorch_lightning.utilities.model_summary.model_summary import summarize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Source construction helpers
# ---------------------------------------------------------------------------


def build_input_sources(args: Namespace) -> list[GenomicFeatureSource]:
    """Create the ordered list of 1-D input feature sources from CLI args.

    The order is always:
    1. DNA sequence (always present)
    2. Bigwig signals (if ``--bw_files``)
    3. CNV track (if ``--cnv_file``)
    4. Orca auxiliary features (if ``--orca_aux_bed_file``)
    """
    sources: list[GenomicFeatureSource] = []

    # 1. DNA sequence — always present
    sources.append(SequenceFeatureSource(genome=args.genome))

    # 2. Bigwig signals
    if args.bw_files:
        sources.append(
            BigWigFeatureSource(
                file_paths=args.bw_files,
                transforms=args.bw_transforms,
            )
        )

    # 3. CNV
    if args.cnv_file:
        sources.append(
            CNVFeatureSource(
                seg_file=args.cnv_file,
                log_transform=args.cnv_log_transform,
            )
        )

    # 4. Orca auxiliary
    if args.orca_aux_bed_file and args.orca_aux_features_file:
        sources.append(
            OrcaAuxFeatureSource(
                bed_file=args.orca_aux_bed_file,
                features_file=args.orca_aux_features_file,
            )
        )

    return sources


def build_target_source(args: Namespace) -> CoolFeatureSource:
    """Create the 2-D target source from CLI args."""
    return CoolFeatureSource(
        file_paths=args.cool_files,
        resolution=args.resolution,
        normalization=args.target_normalization,
        balance=args.balance,
        akita_clip=args.akita_clip,
        orca_expected_npy=args.orca_expected_npy,
        orca_downsample_to=args.orca_downsample_to,
        corigami_output_size=args.corigami_output_size,
        crop_size=args.target_crop_size,
        min_clip=args.target_min_clip,
        max_clip=args.target_max_clip,
    )


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def _normalise_chroms(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure ``chrom`` column has ``chr`` prefix."""
    df = df.copy()
    df["chrom"] = (
        df["chrom"].astype(str).apply(lambda c: c if c.startswith("chr") else f"chr{c}")
    )
    return df


def _resolve_chrom_splits(args: Namespace) -> tuple[list[str], list[str]]:
    """Return (val_chroms, test_chroms) from CLI args or a named fold."""
    if args.val_chroms is not None and args.test_chroms is not None:
        return args.val_chroms, args.test_chroms
    if args.use_fold is not None:
        fold_cfg = five_fold_config(args.use_fold)
        return fold_cfg["val_chroms"], fold_cfg["test_chroms"]
    raise ValueError("Must provide either --val_chroms + --test_chroms, or --use_fold.")


def build_datasets(
    args: Namespace,
) -> dict:
    """Build train / val / test datasets from CLI arguments.

    Two modes:
    - **Fixed-interval**: ``--intervals_file`` provided.
    - **Random-mode**: ``--intervals_file`` omitted.

    Returns
    -------
    dict
        Keys: ``train_ds``, ``val_ds``, ``test_ds``,
        ``train_df``, ``val_df``, ``test_df``,
        ``val_chroms``, ``test_chroms``.
    """
    from epifold.utils import HG38_CHROM_SIZES

    val_chroms, test_chroms = _resolve_chrom_splits(args)
    all_chroms = list(HG38_CHROM_SIZES.keys())
    train_chroms = [c for c in all_chroms if c not in val_chroms + test_chroms]

    # Build shared feature sources (constructed once, shared across splits)
    input_sources = build_input_sources(args)
    target_source = build_target_source(args)

    random_window_bins = args.window_size // args.resolution

    if args.intervals_file is not None:
        # ---- Fixed-interval mode ----
        intervals = _normalise_chroms(pd.read_csv(args.intervals_file))

        lengths = intervals["end"] - intervals["start"]
        if not (lengths == args.window_size).all():
            raise ValueError(
                f"All intervals must be {args.window_size} bp, "
                f"found sizes: {lengths.unique().tolist()}"
            )

        train_df = intervals[
            ~intervals["chrom"].isin(val_chroms + test_chroms)
        ].reset_index(drop=True)
        val_df = intervals[intervals["chrom"].isin(val_chroms)].reset_index(drop=True)
        test_df = intervals[intervals["chrom"].isin(test_chroms)].reset_index(drop=True)

        train_ds = ChromatinInteractionDataset(
            intervals=train_df,
            input_sources=input_sources,
            target_source=target_source,
            rc_prob=args.rc_prob,
            shift_prob=args.shift_prob,
            max_seq_shift=args.max_seq_shift,
            verbose=args.verbose,
            dataset_name="train",
        )
        val_ds = ChromatinInteractionDataset(
            intervals=val_df,
            input_sources=input_sources,
            target_source=target_source,
            verbose=args.verbose,
            dataset_name="val",
        )
        test_ds = ChromatinInteractionDataset(
            intervals=test_df,
            input_sources=input_sources,
            target_source=target_source,
            verbose=args.verbose,
            dataset_name="test",
        )

    else:
        # ---- Random-mode: no intervals file ----
        if args.random_samples_per_epoch is None:
            raise ValueError(
                "--random_samples_per_epoch is required when --intervals_file is not provided."
            )
        train_df = pd.DataFrame()
        val_df = pd.DataFrame()
        test_df = pd.DataFrame()

        train_ds = ChromatinInteractionDataset(
            intervals=None,
            input_sources=input_sources,
            target_source=target_source,
            rc_prob=args.rc_prob,
            shift_prob=args.shift_prob,
            max_seq_shift=args.max_seq_shift,
            random_samples_per_epoch=args.random_samples_per_epoch,
            random_window_bins=random_window_bins,
            random_window_bp=args.window_size,
            random_nan_ratio_threshold=args.random_nan_threshold,
            use_chroms=train_chroms,
            verbose=args.verbose,
            dataset_name="train",
        )
        val_ds = ChromatinInteractionDataset(
            intervals=None,
            input_sources=input_sources,
            target_source=target_source,
            random_samples_per_epoch=int(
                args.random_samples_per_epoch * 0.2
            ),  # 20% validation
            random_window_bins=random_window_bins,
            random_window_bp=args.window_size,
            random_nan_ratio_threshold=args.random_nan_threshold,
            use_chroms=val_chroms,
            verbose=args.verbose,
            dataset_name="val",
        )
        test_ds = ChromatinInteractionDataset(
            intervals=None,
            input_sources=input_sources,
            target_source=target_source,
            random_samples_per_epoch=int(
                args.random_samples_per_epoch * 0.2
            ),  # 20% test
            random_window_bins=random_window_bins,
            random_window_bp=args.window_size,
            random_nan_ratio_threshold=args.random_nan_threshold,
            use_chroms=test_chroms,
            verbose=args.verbose,
            dataset_name="test",
        )

    logger.info(
        "Split sizes — train: %d, val: %d, test: %d",
        len(train_ds),
        len(val_ds),
        len(test_ds),
    )

    return dict(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        val_chroms=val_chroms,
        test_chroms=test_chroms,
    )


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

_DEFAULT_MODEL_PARAMS = dict(
    embedding_dim=256,
    encoder_params=dict(
        n_blocks=9,
        stem_kernel_size=15,
        stem_channels=64,
        channel_init=64,
        kernel_size=5,
        norm=True,
        pool_func="attn",
        pool_size=2,
        residual=True,
    ),
    transformer_params=dict(
        n_blocks=1,
        n_heads=8,
        n_pos_features=32,
        key_len=64,
        value_len=64,
        pos_dropout=0.01,
        attn_dropout=0.05,
        ff_dropout=0.05,
    ),
    decoder_params=dict(
        n_blocks=6,
        stem_channels=128,
        channel_init=128,
        dilation_mult=2,
        norm=True,
        residual=True,
        dropout=0.05,
    ),
)


def _training_devices(value):
    if value == "cpu" or (value == "auto" and not torch.cuda.is_available()):
        return "cpu"
    if value == "auto":
        return list(range(torch.cuda.device_count()))
    return [int(device) for device in value.split(",")]


def build_model(
    args: Namespace,
    train_ds: ChromatinInteractionDataset,
    val_chroms: list[str],
    test_chroms: list[str],
):
    """Create the EpiFoldLightning module."""

    devices = _training_devices(args.devices)
    logger.info("Using devices: %s", devices)

    # Data params (metadata stored in checkpoint)
    data_params = dict(
        cool_files=args.cool_files,
        resolution=args.resolution,
        balance=args.balance,
        genome=args.genome,
        window_size=args.window_size,
        bw_files=args.bw_files,
        bw_transforms=args.bw_transforms,
        cnv_file=args.cnv_file,
        cnv_log_transform=args.cnv_log_transform,
        target_crop_size=args.target_crop_size,
        target_normalization=args.target_normalization,
        target_min_clip=args.target_min_clip,
        target_max_clip=args.target_max_clip,
        akita_clip=args.akita_clip,
        orca_expected_npy=args.orca_expected_npy,
        orca_downsample_to=args.orca_downsample_to,
        corigami_output_size=args.corigami_output_size,
        orca_aux_bed_file=args.orca_aux_bed_file,
        orca_aux_features_file=args.orca_aux_features_file,
        augmentation=dict(
            rc_prob=args.rc_prob,
            shift_prob=args.shift_prob,
            max_seq_shift=args.max_seq_shift,
        ),
        # splits — saved so checkpoints are self-describing
        use_fold=args.use_fold,
        val_chroms=val_chroms,
        test_chroms=test_chroms,
        intervals_file=args.intervals_file,
        random_samples_per_epoch=args.random_samples_per_epoch,
        seed=args.seed,
        init_checkpoint=(
            os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None
        ),
    )

    model_params = dict(
        input_seq_len=args.window_size,
        input_channels=train_ds[0][0].shape[0],
        chunk_size=train_ds.resolution,
        target_crop_size=args.target_crop_size,
        n_tasks=len(args.cool_files),
        **_DEFAULT_MODEL_PARAMS,
    )

    # Override from YAML
    if args.model_params:
        with open(args.model_params) as f:
            model_params.update(yaml.safe_load(f))
        shutil.copy2(
            args.model_params, os.path.join(args.output_dir, "model_params.yaml")
        )

    train_params = dict(
        batch_size=args.batch_size,
        devices=devices,
        num_workers=args.num_workers,
        learning_rate=args.learning_rate,
        precision=args.precision,
        weight_decay=args.weight_decay,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
        pearson_loss_weight=args.pearson_loss_weight,
        signal_loss_weights=args.signal_loss_weights,
        hotspot_loss_weight=args.hotspot_loss_weight,
        hotspot_quantile=args.hotspot_quantile,
        hotspot_min_target=args.hotspot_min_target,
        hotspot_mode=args.hotspot_mode,
        hotspot_patch_size=args.hotspot_patch_size,
        hotspot_cardinal_enrichment=args.hotspot_cardinal_enrichment,
        hotspot_min_center_mean=args.hotspot_min_center_mean,
        hotspot_background_size=args.hotspot_background_size,
        hotspot_min_pixels=args.hotspot_min_pixels,
        hotspot_min_span=args.hotspot_min_span,
        hotspot_donut_enrichment=args.hotspot_donut_enrichment,
        hotspot_stripe_enrichment=args.hotspot_stripe_enrichment,
        target_normalization=args.target_normalization,
        compile_model=args.compile_model,
        max_epochs=args.max_epochs,
        output_dir=args.output_dir,
        checkpoint=True,
        early_stopping=True,
        patience=args.patience,
        verbose=args.verbose,
        init_checkpoint=(
            os.path.abspath(args.init_checkpoint) if args.init_checkpoint else None
        ),
    )

    scheduler_params = dict(
        warmup_epochs=args.warmup_epochs,
        T_max=max(1, args.max_epochs - args.warmup_epochs),
        eta_min=1e-6,
    )

    lightning_model = epifold.lighting.EpiFoldLightning(
        data_params=data_params,
        model_params=model_params,
        train_params=train_params,
        scheduler_params=scheduler_params,
    )

    if args.init_checkpoint:
        init_checkpoint = os.path.abspath(args.init_checkpoint)
        logger.info("Initializing model weights from %s", init_checkpoint)
        checkpoint = torch.load(
            init_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        state_dict = checkpoint.get("state_dict", checkpoint)
        if "state_dict" in checkpoint or any(key.startswith("model.") for key in state_dict):
            lightning_model.load_state_dict(state_dict, strict=True)
        else:
            lightning_model.model.load_state_dict(state_dict, strict=True)

    return lightning_model, devices


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def run_training(args: Namespace) -> None:
    """Full training pipeline: build -> train -> predict -> save."""
    pl.seed_everything(args.seed, workers=True)
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- logging ----
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    _setup_logging(args.output_dir, local_rank, args.verbose)
    logger.info("Command: %s", " ".join(sys.argv))
    logger.info("Hostname: %s", os.uname().nodename)
    if torch.cuda.is_available():
        logger.info(
            "GPU: %s x %d",
            torch.cuda.get_device_name(local_rank),
            torch.cuda.device_count(),
        )
    logger.info("Args: %s", args)

    # ---- datasets ----
    data = build_datasets(args)
    train_ds, val_ds, test_ds = data["train_ds"], data["val_ds"], data["test_ds"]

    # ---- model ----
    lightning_model, devices = build_model(
        args, train_ds, data["val_chroms"], data["test_chroms"]
    )

    # Log model info
    with open(os.path.join(args.output_dir, "model.txt"), "w") as f:
        f.write(str(lightning_model))

    logger.info("Encoder RF: %s", lightning_model.model.seq_encoder.receptive_field)
    decoder_tower = (
        getattr(lightning_model.model, "decoder_tower", None)
        or lightning_model.model.decoder.tower
    )
    logger.info("Decoder RF: %s", decoder_tower.receptive_field)
    summary = summarize(lightning_model, max_depth=1)
    logger.info("\n%s", summary)
    # ---- train ----
    logger.info("Starting training")
    trainer = lightning_model.train_on_dataset(train_ds, val_ds)
    logger.info("Training complete")

    # ---- evaluate on test set (rank 0 only) ----
    # if local_rank == 0:
    # _evaluate_and_save(args, trainer, lightning_model, data, devices)


def _evaluate_and_save(args, trainer, lightning_model, data, devices):
    """Load best checkpoint, predict on test set, compute loss, save artefacts."""
    best_ckpt = trainer.checkpoint_callback.best_model_path
    logger.info("Best checkpoint: %s", best_ckpt)

    model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(best_ckpt)
    model.eval()

    test_ds = data["test_ds"]
    preds = model.predict_on_dataset(
        test_ds,
        devices=[devices[0]] if devices else "cpu",
    )
    np.save(os.path.join(args.output_dir, "preds.npy"), preds)

    # Compute test MSE
    y = torch.stack([x[1] for x in test_ds]).detach().cpu().numpy()
    test_mse = float(np.mean((preds - y) ** 2))
    logger.info("Test MSE: %.6f", test_mse)

    # Save splits
    for name in ("train", "val", "test"):
        data[f"{name}_df"].to_csv(
            os.path.join(args.output_dir, f"{name}.csv.gz"),
            index=False,
            compression="gzip",
        )

    logger.info("Done — outputs saved to %s", args.output_dir)


def _setup_logging(output_dir: str, local_rank: int, verbose: bool) -> None:
    """Configure file + console logging (file only on rank 0)."""
    root = logging.getLogger()

    # Remove existing handlers to avoid double logging
    for h in list(root.handlers):
        root.removeHandler(h)

    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if local_rank == 0:
        fh = logging.FileHandler(os.path.join(output_dir, "train.log"))
        fh.setFormatter(fmt)
        root.addHandler(fh)

        if verbose:
            v_logger = logging.getLogger("dataset_verbose")
            v_logger.setLevel(logging.INFO)
            v_logger.propagate = False
            v_fh = logging.FileHandler(os.path.join(output_dir, "sampling.log"))
            v_fh.setFormatter(logging.Formatter("%(message)s"))
            v_logger.addHandler(v_fh)

        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        root.addHandler(ch)


# ---------------------------------------------------------------------------
# Inter-chromosomal training
# ---------------------------------------------------------------------------


def build_inter_target_source(args: Namespace) -> InterCoolFeatureSource:
    """Create the inter-chromosomal 2-D target source from CLI args."""
    return InterCoolFeatureSource(
        file_paths=args.cool_files,
        resolution=args.resolution,
        crop_size=args.target_crop_size,
        min_clip=args.target_min_clip,
        max_clip=args.target_max_clip,
    )


def build_inter_datasets(args: Namespace) -> dict:
    """Build train / val / test datasets for inter-chromosomal mode.

    Three modes (in priority order):
    1. ``--inter_intervals_dir``: load pre-computed train/val/test CSVs from directory
    2. ``--inter_intervals_file``: single CSV, split by chromosome pairs
    3. Random sampling: ``--inter_random_samples_per_epoch``

    Returns
    -------
    dict
        Keys: ``train_ds``, ``val_ds``, ``test_ds``,
        ``train_df``, ``val_df``, ``test_df``,
        ``val_chroms``, ``test_chroms``.
    """
    input_sources = build_input_sources(args)
    target_source = build_inter_target_source(args)

    random_window_bins = args.window_size // args.resolution

    if args.inter_intervals_dir is not None:
        # ---- Pre-computed intervals from preprocess_inter.py ----
        # No need for fold/chrom splits — CSVs already contain train/val/test
        intervals_dir = args.inter_intervals_dir
        logger.info("Loading pre-computed inter intervals from: %s", intervals_dir)

        train_df = _normalise_inter_chroms(
            pd.read_csv(os.path.join(intervals_dir, "train.csv"))
        )
        val_df = _normalise_inter_chroms(
            pd.read_csv(os.path.join(intervals_dir, "val.csv"))
        )
        test_df = _normalise_inter_chroms(
            pd.read_csv(os.path.join(intervals_dir, "test.csv"))
        )

        # Extract chrom lists from CSVs for metadata
        all_chroms_in_df = set(
            train_df["chrom1"].tolist() + train_df["chrom2"].tolist()
            + val_df["chrom1"].tolist() + val_df["chrom2"].tolist()
            + test_df["chrom1"].tolist() + test_df["chrom2"].tolist()
        )
        val_chroms = sorted(
            set(val_df["chrom1"].tolist() + val_df["chrom2"].tolist())
            - set(train_df["chrom1"].tolist() + train_df["chrom2"].tolist())
        )
        test_chroms = sorted(
            set(test_df["chrom1"].tolist() + test_df["chrom2"].tolist())
            - set(train_df["chrom1"].tolist() + train_df["chrom2"].tolist())
            - set(val_chroms)
        )

        train_ds = InterChromDataset(
            intervals=train_df,
            input_sources=input_sources,
            target_source=target_source,
            rc_prob=args.rc_prob,
            shift_prob=args.shift_prob,
            max_seq_shift=args.max_seq_shift,
            coordinate_jitter_bp=args.inter_coordinate_jitter_bp,
            samples_per_epoch=args.inter_samples_per_epoch,
            hotspot_fraction=args.inter_hotspot_fraction,
            hard_negative_fraction=args.inter_hard_negative_fraction,
            hard_negative_min_layer=args.inter_hard_negative_min_layer,
            split_mode="train",
            verbose=args.verbose,
            dataset_name="inter_train",
        )
        val_ds = InterChromDataset(
            intervals=val_df,
            input_sources=input_sources,
            target_source=target_source,
            split_mode="val",
            verbose=args.verbose,
            dataset_name="inter_val",
        )
        test_ds = InterChromDataset(
            intervals=test_df,
            input_sources=input_sources,
            target_source=target_source,
            split_mode="test",
            verbose=args.verbose,
            dataset_name="inter_test",
        )

    else:
        # ---- Need fold/chrom splits for other modes ----
        val_chroms, test_chroms = _resolve_chrom_splits(args)
        all_chroms = list(HG38_CHROM_SIZES.keys())
        train_chroms = [c for c in all_chroms if c not in val_chroms + test_chroms]

        if args.inter_intervals_file is not None:
            # ---- Fixed-interval mode ----
            intervals = _normalise_inter_chroms(pd.read_csv(args.inter_intervals_file))

            train_df = intervals[
                ~intervals["chrom1"].isin(val_chroms + test_chroms)
                & ~intervals["chrom2"].isin(val_chroms + test_chroms)
            ].reset_index(drop=True)
            val_df = intervals[
                intervals["chrom1"].isin(val_chroms)
                | intervals["chrom2"].isin(val_chroms)
            ].reset_index(drop=True)
            test_df = intervals[
                (intervals["chrom1"].isin(test_chroms)
                 | intervals["chrom2"].isin(test_chroms))
                & ~intervals["chrom1"].isin(val_chroms)
                & ~intervals["chrom2"].isin(val_chroms)
            ].reset_index(drop=True)

            train_ds = InterChromDataset(
                intervals=train_df,
                input_sources=input_sources,
                target_source=target_source,
                rc_prob=args.rc_prob,
                shift_prob=args.shift_prob,
                max_seq_shift=args.max_seq_shift,
                coordinate_jitter_bp=args.inter_coordinate_jitter_bp,
                samples_per_epoch=args.inter_samples_per_epoch,
                hotspot_fraction=args.inter_hotspot_fraction,
                hard_negative_fraction=args.inter_hard_negative_fraction,
                hard_negative_min_layer=args.inter_hard_negative_min_layer,
                train_chroms=train_chroms,
                val_chroms=val_chroms,
                test_chroms=test_chroms,
                split_mode="train",
                verbose=args.verbose,
                dataset_name="inter_train",
            )
            val_ds = InterChromDataset(
                intervals=val_df,
                input_sources=input_sources,
                target_source=target_source,
                train_chroms=train_chroms,
                val_chroms=val_chroms,
                test_chroms=test_chroms,
                split_mode="val",
                verbose=args.verbose,
                dataset_name="inter_val",
            )
            test_ds = InterChromDataset(
                intervals=test_df,
                input_sources=input_sources,
                target_source=target_source,
                train_chroms=train_chroms,
                val_chroms=val_chroms,
                test_chroms=test_chroms,
                split_mode="test",
                verbose=args.verbose,
                dataset_name="inter_test",
            )
        else:
            # ---- Random-mode ----
            if args.inter_random_samples_per_epoch is None:
                raise ValueError(
                    "--inter_random_samples_per_epoch is required when "
                    "--inter_intervals_dir and --inter_intervals_file are not provided "
                    "and --inter_mode is set."
                )
            train_df = pd.DataFrame()
            val_df = pd.DataFrame()
            test_df = pd.DataFrame()

            train_ds = InterChromDataset(
                intervals=None,
                input_sources=input_sources,
                target_source=target_source,
                rc_prob=args.rc_prob,
                shift_prob=args.shift_prob,
                max_seq_shift=args.max_seq_shift,
                coordinate_jitter_bp=args.inter_coordinate_jitter_bp,
                random_samples_per_epoch=args.inter_random_samples_per_epoch,
                random_window_bins=random_window_bins,
                train_chroms=train_chroms,
                val_chroms=val_chroms,
                test_chroms=test_chroms,
                split_mode="train",
                verbose=args.verbose,
                dataset_name="inter_train",
            )
            val_ds = InterChromDataset(
                intervals=None,
                input_sources=input_sources,
                target_source=target_source,
                random_samples_per_epoch=max(1, int(args.inter_random_samples_per_epoch * 0.2)),
                random_window_bins=random_window_bins,
                train_chroms=train_chroms,
                val_chroms=val_chroms,
                test_chroms=test_chroms,
                split_mode="val",
                verbose=args.verbose,
                dataset_name="inter_val",
            )
            test_ds = InterChromDataset(
                intervals=None,
                input_sources=input_sources,
                target_source=target_source,
                random_samples_per_epoch=max(1, int(args.inter_random_samples_per_epoch * 0.2)),
                random_window_bins=random_window_bins,
                train_chroms=train_chroms,
                val_chroms=val_chroms,
                test_chroms=test_chroms,
                split_mode="test",
                verbose=args.verbose,
                dataset_name="inter_test",
            )

    logger.info(
        "Inter-chromosomal split sizes — train: %d, val: %d, test: %d",
        len(train_ds),
        len(val_ds),
        len(test_ds),
    )

    return dict(
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        val_chroms=val_chroms,
        test_chroms=test_chroms,
    )


def _normalise_inter_chroms(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure inter-chromosomal interval columns have 'chr' prefix."""
    df = df.copy()
    for col in ("chrom1", "chrom2"):
        df[col] = (
            df[col].astype(str).apply(lambda c: c if c.startswith("chr") else f"chr{c}")
        )
    return df


def build_inter_model(
    args: Namespace,
    train_ds: InterChromDataset,
    val_chroms: list[str],
    test_chroms: list[str],
):
    """Create the EpiFoldInterLightning module."""

    devices = _training_devices(args.devices)
    logger.info("Using devices: %s", devices)

    # Data params
    data_params = dict(
        cool_files=args.cool_files,
        resolution=args.resolution,
        genome=args.genome,
        window_size=args.window_size,
        bw_files=args.bw_files,
        bw_transforms=args.bw_transforms,
        cnv_file=args.cnv_file,
        cnv_log_transform=args.cnv_log_transform,
        target_crop_size=args.target_crop_size,
        target_min_clip=args.target_min_clip,
        target_max_clip=args.target_max_clip,
        augmentation=dict(
            rc_prob=args.rc_prob,
            shift_prob=args.shift_prob,
            max_seq_shift=args.max_seq_shift,
        ),
        use_fold=args.use_fold,
        val_chroms=val_chroms,
        test_chroms=test_chroms,
        inter_intervals_file=args.inter_intervals_file,
        inter_random_samples_per_epoch=args.inter_random_samples_per_epoch,
        inter_samples_per_epoch=args.inter_samples_per_epoch,
        seed=args.seed,
    )

    # Get input channels from a sample
    sample = train_ds[0]
    input_channels = sample[0].shape[0]  # input1 shape

    # Model architecture params
    model_params = dict(
        input_seq_len=args.window_size,
        input_channels=input_channels,
        chunk_size=train_ds.resolution,
        target_crop_size=args.target_crop_size,
        n_tasks=len(args.cool_files),
        inter_mode=True,
        **_DEFAULT_MODEL_PARAMS,
    )

    # Override from YAML
    if args.model_params:
        with open(args.model_params) as f:
            model_params.update(yaml.safe_load(f))
        model_params["inter_mode"] = True  # Force inter_mode
        shutil.copy2(
            args.model_params, os.path.join(args.output_dir, "model_params.yaml")
        )
    train_params = dict(
        batch_size=args.batch_size,
        devices=devices,
        num_workers=args.num_workers,
        learning_rate=args.learning_rate,
        precision=args.precision,
        weight_decay=args.weight_decay,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
        pearson_loss_weight=args.pearson_loss_weight,
        signal_loss_weights=args.signal_loss_weights,
        hotspot_loss_weight=args.hotspot_loss_weight,
        hotspot_quantile=args.hotspot_quantile,
        hotspot_min_target=args.hotspot_min_target,
        hotspot_mode=args.hotspot_mode,
        hotspot_patch_size=args.hotspot_patch_size,
        hotspot_cardinal_enrichment=args.hotspot_cardinal_enrichment,
        hotspot_min_center_mean=args.hotspot_min_center_mean,
        hotspot_background_size=args.hotspot_background_size,
        hotspot_min_pixels=args.hotspot_min_pixels,
        hotspot_min_span=args.hotspot_min_span,
        hotspot_donut_enrichment=args.hotspot_donut_enrichment,
        hotspot_stripe_enrichment=args.hotspot_stripe_enrichment,
        target_normalization=args.target_normalization,
        compile_model=args.compile_model,
        inter_samples_per_epoch=args.inter_samples_per_epoch,
        seed=args.seed,
        max_epochs=args.max_epochs,
        output_dir=args.output_dir,
        checkpoint=True,
        early_stopping=True,
        patience=args.patience,
        verbose=args.verbose,
    )

    scheduler_params = dict(
        warmup_epochs=args.warmup_epochs,
        T_max=max(1, args.max_epochs - args.warmup_epochs),
        eta_min=1e-6,
    )

    lightning_model = epifold.lighting.EpiFoldInterLightning(
        data_params=data_params,
        model_params=model_params,
        train_params=train_params,
        scheduler_params=scheduler_params,
    )

    return lightning_model, devices


def run_inter_training(args: Namespace) -> None:
    """Full inter-chromosomal training pipeline."""
    pl.seed_everything(args.seed, workers=True)
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- logging ----
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    _setup_logging(args.output_dir, local_rank, args.verbose)
    logger.info("Command: %s", " ".join(sys.argv))
    logger.info("Hostname: %s", os.uname().nodename)
    logger.info("Mode: inter-chromosomal")
    if torch.cuda.is_available():
        logger.info(
            "GPU: %s x %d",
            torch.cuda.get_device_name(local_rank),
            torch.cuda.device_count(),
        )
    logger.info("Args: %s", args)

    # ---- datasets ----
    data = build_inter_datasets(args)
    train_ds, val_ds = data["train_ds"], data["val_ds"]

    # ---- model ----
    lightning_model, devices = build_inter_model(
        args, train_ds, data["val_chroms"], data["test_chroms"]
    )

    # Log model info
    with open(os.path.join(args.output_dir, "model.txt"), "w") as f:
        f.write(str(lightning_model))

    summary = summarize(lightning_model, max_depth=1)
    logger.info("\n%s", summary)

    # ---- train ----
    logger.info("Starting inter-chromosomal training")
    lightning_model.train_on_dataset(train_ds, val_ds)
    logger.info("Training complete")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    """Parse CLI arguments and run training."""
    args = parse_args()
    if args.inter_mode:
        run_inter_training(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()
