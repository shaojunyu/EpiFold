#!/usr/bin/env python3
"""Train EpiFold with a mixture of cis and synthetic-junction negatives.

This task-local entry point deliberately leaves the canonical EpiFold CLI,
datasets, and model code unchanged. Synthetic samples concatenate two random
half-windows from distinct chromosomes. Their target combines two cis blocks
with the observed inter-chromosomal background block from the same cooler.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import InterCoolFeatureSource
from epifold.lighting import EpiFoldLightning
from epifold.training.cli import build_parser
from epifold.training.train import _setup_logging, build_datasets, build_model
from epifold.utils import HG38_CHROM_SIZES

logger = logging.getLogger(__name__)


class SyntheticJunctionMixDataset(Dataset):
    """Randomly replace a fraction of cis samples with junction negatives."""

    def __init__(
        self,
        base_dataset: ChromatinInteractionDataset,
        inter_target_source: InterCoolFeatureSource,
        fraction: float,
        allowed_chroms: Sequence[str],
        segment_pool: pd.DataFrame | None = None,
        return_sample_type: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("synthetic junction fraction must be in [0, 1]")
        if not base_dataset.random_mode:
            raise ValueError("synthetic junction mixing requires random sampling mode")
        if base_dataset.target_source.normalization != "log2":
            raise ValueError("synthetic junction targets require log2 normalization")
        if base_dataset.target_source.balance:
            raise ValueError("synthetic junction targets require unbalanced contacts")
        if base_dataset.target_source.crop_size:
            raise ValueError("synthetic junction targets require target_crop_size=0")
        if base_dataset.random_window_bp % 2:
            raise ValueError("window size must be even")
        if inter_target_source.resolution != base_dataset.resolution:
            raise ValueError("cis and inter target resolutions must match")

        allowed = list(dict.fromkeys(allowed_chroms))
        if len(allowed) < 2:
            raise ValueError("at least two allowed chromosomes are required")
        missing = [chrom for chrom in allowed if chrom not in HG38_CHROM_SIZES]
        if missing:
            raise ValueError(f"unknown chromosomes: {missing}")

        self.base_dataset = base_dataset
        self.inter_target_source = inter_target_source
        self.fraction = float(fraction)
        self.allowed_chroms = allowed
        self.resolution = base_dataset.resolution
        self.random_window_bp = int(base_dataset.random_window_bp)
        self.half_window_bp = self.random_window_bp // 2
        self.prediction_mode = False
        self.last_synthetic_metadata: dict | None = None
        self.return_sample_type = bool(return_sample_type)

        self.segment_pool = None
        if segment_pool is not None:
            required = {"chrom", "start", "end"}
            if not required.issubset(segment_pool.columns):
                raise ValueError(f"segment pool requires columns {sorted(required)}")
            pool = segment_pool[segment_pool["chrom"].isin(allowed)].copy()
            lengths = pool["end"] - pool["start"]
            if pool.empty or not (lengths == self.half_window_bp).all():
                raise ValueError(
                    "segment pool is empty or contains intervals with the wrong length"
                )
            self.segment_pool = pool.reset_index(drop=True)

        available = np.asarray(
            [HG38_CHROM_SIZES[c] - self.half_window_bp for c in allowed],
            dtype=np.float64,
        )
        if np.any(available <= 0):
            raise ValueError("all allowed chromosomes must exceed the half-window size")
        self._chrom_weights = available / available.sum()
        logger.info(
            "Synthetic junction mix: fraction=%.3f, half_window=%d, chroms=%s",
            self.fraction,
            self.half_window_bp,
            ",".join(self.allowed_chroms),
        )
        if self.segment_pool is not None:
            logger.info(
                "Activity-matched segment pool: %d intervals across %d chromosomes",
                len(self.segment_pool),
                self.segment_pool["chrom"].nunique(),
            )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def _sample_chrom_pair(self) -> tuple[str, str]:
        first = int(np.random.choice(len(self.allowed_chroms), p=self._chrom_weights))
        second_weights = self._chrom_weights.copy()
        second_weights[first] = 0.0
        second_weights /= second_weights.sum()
        second = int(np.random.choice(len(self.allowed_chroms), p=second_weights))
        return self.allowed_chroms[first], self.allowed_chroms[second]

    def _sample_interval(self, chrom: str) -> tuple[int, int]:
        max_start_bin = (
            HG38_CHROM_SIZES[chrom] - self.half_window_bp
        ) // self.resolution
        if max_start_bin <= 0:
            raise RuntimeError(f"chromosome {chrom} is too short for a half-window")
        start = int(np.random.randint(0, max_start_bin + 1)) * self.resolution
        return start, start + self.half_window_bp

    def _sample_segments(self) -> tuple[str, int, int, str, int, int]:
        if self.segment_pool is None:
            chrom1, chrom2 = self._sample_chrom_pair()
            start1, end1 = self._sample_interval(chrom1)
            start2, end2 = self._sample_interval(chrom2)
            return chrom1, start1, end1, chrom2, start2, end2

        first_index = int(np.random.randint(len(self.segment_pool)))
        first = self.segment_pool.iloc[first_index]
        alternatives = self.segment_pool.index[
            self.segment_pool["chrom"] != first["chrom"]
        ].to_numpy()
        second = self.segment_pool.iloc[int(np.random.choice(alternatives))]
        return (
            str(first["chrom"]),
            int(first["start"]),
            int(first["end"]),
            str(second["chrom"]),
            int(second["start"]),
            int(second["end"]),
        )

    def synthetic_sample(self) -> tuple[torch.Tensor, torch.Tensor]:
        chrom1, start1, end1, chrom2, start2, end2 = self._sample_segments()

        aug1 = self.base_dataset._apply_stochastic_augmentation(
            chrom1, start1, end1
        )
        aug2 = self.base_dataset._apply_stochastic_augmentation(
            chrom2, start2, end2
        )
        rc1 = bool(aug1["apply_rc"])
        rc2 = bool(aug2["apply_rc"])
        input1 = self.base_dataset._build_input(
            chrom1, aug1["new_start"], aug1["new_end"], rc1
        )
        input2 = self.base_dataset._build_input(
            chrom2, aug2["new_start"], aug2["new_end"], rc2
        )
        inputs = torch.cat((input1, input2), dim=-1)

        cool1 = self.base_dataset._to_cool_chrom(chrom1)
        cool2 = self.base_dataset._to_cool_chrom(chrom2)
        cis1 = self.base_dataset.target_source.fetch(
            cool1, start1, end1, rc=rc1
        )
        cis2 = self.base_dataset.target_source.fetch(
            cool2, start2, end2, rc=rc2
        )
        cross = self.inter_target_source.fetch(
            chrom1, start1, end1, chrom2, start2, end2
        )
        if rc1:
            cross = cross[:, ::-1, :]
        if rc2:
            cross = cross[:, :, ::-1]
        top = np.concatenate((cis1, cross), axis=-1)
        bottom = np.concatenate((cross.swapaxes(-1, -2), cis2), axis=-1)
        target = np.concatenate((top, bottom), axis=-2)
        target_tensor = torch.tensor(target.copy(), dtype=torch.float32)

        self.last_synthetic_metadata = {
            "chrom1": chrom1,
            "start1": start1,
            "end1": end1,
            "rc1": rc1,
            "input_shift1": int(aug1["shift"]),
            "chrom2": chrom2,
            "start2": start2,
            "end2": end2,
            "rc2": rc2,
            "input_shift2": int(aug2["shift"]),
        }
        if self.base_dataset.verbose:
            logger.info("[SYNTHETIC] %s", self.last_synthetic_metadata)
        if self.return_sample_type:
            return inputs, target_tensor, torch.tensor(1.0)
        return inputs, target_tensor

    def __getitem__(self, idx: int):
        if self.fraction > 0 and np.random.random() < self.fraction:
            return self.synthetic_sample()
        sample = self.base_dataset[idx]
        if self.return_sample_type:
            return sample[0], sample[1], torch.tensor(0.0)
        return sample


class SVHardNegativeLightning(EpiFoldLightning):
    """Task-local Lightning variant with a synthetic cross-block FP penalty."""

    def _cross_fp_loss(self, prediction, target, is_synthetic):
        weight = float(self.train_params.get("synthetic_cross_fp_loss_weight", 0.0))
        if weight <= 0 or not torch.any(is_synthetic > 0.5):
            return prediction.new_zeros(()), prediction.new_zeros(())
        half = prediction.shape[-1] // 2
        pred_cross = prediction[:, :, :half, half:]
        target_cross = target[:, :, :half, half:]
        sample_mask = (is_synthetic > 0.5).reshape(-1, 1, 1, 1)
        max_target = float(self.train_params.get("synthetic_fp_max_target", 0.0))
        candidates = pred_cross[(target_cross <= max_target) & sample_mask]
        if candidates.numel() == 0:
            return prediction.new_zeros(()), prediction.new_zeros(())
        quantile = float(self.train_params.get("synthetic_fp_quantile", 0.99))
        cutoff = torch.quantile(candidates.detach().float(), quantile)
        hard = candidates[candidates.detach() >= cutoff]
        margin = float(self.train_params.get("synthetic_fp_margin", 0.25))
        loss = F.relu(hard.float() - margin).square().mean()
        return loss, hard.new_tensor(float(hard.numel()))

    def _shared_sv_step(self, batch, prefix):
        inputs, target, is_synthetic = batch
        prediction = self.forward(inputs)
        if isinstance(prediction, tuple):
            prediction = prediction[0]
        base_loss = self._compute_loss(prediction, target, prefix=prefix)
        fp_loss, selected = self._cross_fp_loss(prediction, target, is_synthetic)
        weight = float(self.train_params.get("synthetic_cross_fp_loss_weight", 0.0))
        loss = base_loss + weight * fp_loss
        self.log(
            f"{prefix}_cross_fp_loss",
            fp_loss,
            on_step=(prefix == "train"),
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            f"{prefix}_cross_fp_selected",
            selected,
            on_step=(prefix == "train"),
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            f"{prefix}_synthetic_fraction",
            is_synthetic.float().mean(),
            on_step=(prefix == "train"),
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )
        self.log(
            f"{prefix}_loss",
            loss,
            on_step=(prefix == "train"),
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        metric = self.train_pearson if prefix == "train" else self.val_pearson
        metric.update(target.flatten(start_dim=2), prediction.flatten(start_dim=2))
        self.log(
            f"{prefix}_pearson",
            metric,
            on_step=(prefix == "train"),
            on_epoch=True,
            prog_bar=True,
            logger=True,
            sync_dist=True,
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_sv_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._shared_sv_step(batch, "val")


def parse_args():
    parser = build_parser()
    task = parser.add_argument_group("SV synthetic-junction negatives")
    task.add_argument(
        "--synthetic_junction_fraction",
        type=float,
        default=0.2,
        help="Training fraction replaced by synthetic inter-chromosome junctions.",
    )
    task.add_argument(
        "--synthetic_junction_val_fraction",
        type=float,
        default=0.2,
        help="Validation fraction replaced by held-out synthetic junctions.",
    )
    task.add_argument(
        "--forbidden_train_chroms",
        type=lambda value: [x.strip() for x in value.split(",") if x.strip()],
        default=["chr6", "chr14"],
        help="Chromosomes that must not occur in any training sample.",
    )
    task.add_argument(
        "--dry_run_synthetic_samples",
        type=int,
        default=0,
        help="Fetch this many forced synthetic samples, report them, and exit.",
    )
    task.add_argument(
        "--synthetic_segment_pool",
        default=None,
        help="Optional CSV of activity-matched half-window intervals.",
    )
    task.add_argument("--synthetic_cross_fp_loss_weight", type=float, default=0.0)
    task.add_argument("--synthetic_fp_quantile", type=float, default=0.99)
    task.add_argument("--synthetic_fp_margin", type=float, default=0.25)
    task.add_argument("--synthetic_fp_max_target", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pl.seed_everything(args.seed, workers=True)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    _setup_logging(args.output_dir, local_rank, args.verbose)

    data = build_datasets(args)
    base_train = data["train_ds"]
    base_val = data["val_ds"]
    train_chroms = list(base_train.use_chroms or [])
    forbidden = set(args.forbidden_train_chroms)
    leaked = sorted(forbidden.intersection(train_chroms))
    if leaked:
        raise ValueError(
            f"forbidden chromosomes are still in the training split: {leaked}; "
            "put them in --test_chroms"
        )
    if forbidden.intersection(data["val_chroms"]):
        raise ValueError(
            "forbidden SV chromosomes must be test-only, not validation chromosomes"
        )
    if len(data["val_chroms"]) < 2 and args.synthetic_junction_val_fraction > 0:
        raise ValueError("synthetic validation requires at least two --val_chroms")

    inter_source = InterCoolFeatureSource(
        file_paths=args.cool_files,
        resolution=args.resolution,
        crop_size=0,
        min_clip=args.target_min_clip,
        max_clip=args.target_max_clip,
    )
    segment_pool = (
        pd.read_csv(args.synthetic_segment_pool)
        if args.synthetic_segment_pool
        else None
    )
    use_fp_loss = args.synthetic_cross_fp_loss_weight > 0
    train_ds = SyntheticJunctionMixDataset(
        base_train,
        inter_source,
        args.synthetic_junction_fraction,
        train_chroms,
        segment_pool=segment_pool,
        return_sample_type=use_fp_loss,
    )
    val_ds = SyntheticJunctionMixDataset(
        base_val,
        inter_source,
        args.synthetic_junction_val_fraction,
        data["val_chroms"],
        segment_pool=segment_pool,
        return_sample_type=use_fp_loss,
    )

    manifest = {
        "training_chromosomes": train_chroms,
        "validation_chromosomes": data["val_chroms"],
        "test_only_chromosomes": data["test_chroms"],
        "forbidden_training_chromosomes": args.forbidden_train_chroms,
        "synthetic_junction_fraction": args.synthetic_junction_fraction,
        "synthetic_junction_val_fraction": args.synthetic_junction_val_fraction,
        "synthetic_half_window_bp": train_ds.half_window_bp,
        "synthetic_target": "cis1 + observed inter-chrom + cis2",
        "synthetic_segment_pool": args.synthetic_segment_pool,
        "synthetic_cross_fp_loss_weight": args.synthetic_cross_fp_loss_weight,
        "synthetic_fp_quantile": args.synthetic_fp_quantile,
        "synthetic_fp_margin": args.synthetic_fp_margin,
        "synthetic_fp_max_target": args.synthetic_fp_max_target,
    }
    if local_rank == 0:
        with (Path(args.output_dir) / "synthetic_junction_manifest.json").open("w") as handle:
            json.dump(manifest, handle, indent=2)
    logger.info("Synthetic-junction manifest: %s", manifest)

    if args.dry_run_synthetic_samples:
        for sample_index in range(args.dry_run_synthetic_samples):
            sample = train_ds.synthetic_sample()
            inputs, target = sample[:2]
            logger.info(
                "Dry sample %d: metadata=%s input=%s target=%s finite=%s",
                sample_index,
                train_ds.last_synthetic_metadata,
                tuple(inputs.shape),
                tuple(target.shape),
                bool(torch.isfinite(target).all()),
            )
        return

    model, _ = build_model(
        args, train_ds, data["val_chroms"], data["test_chroms"]
    )
    if use_fp_loss:
        task_model = SVHardNegativeLightning(
            data_params=model.data_params,
            model_params=model.model_params,
            train_params=model.train_params,
            scheduler_params=model.scheduler_params,
        )
        task_model.load_state_dict(model.state_dict(), strict=True)
        del model
        model = task_model
        model.train_params.update(
            synthetic_cross_fp_loss_weight=args.synthetic_cross_fp_loss_weight,
            synthetic_fp_quantile=args.synthetic_fp_quantile,
            synthetic_fp_margin=args.synthetic_fp_margin,
            synthetic_fp_max_target=args.synthetic_fp_max_target,
        )
    model.data_params["synthetic_junction_manifest"] = manifest
    with (Path(args.output_dir) / "model.txt").open("w") as handle:
        handle.write(str(model))
    logger.info("Starting synthetic-junction training")
    trainer = model.train_on_dataset(train_ds, val_ds)
    logger.info(
        "Training complete; best checkpoint=%s",
        trainer.checkpoint_callback.best_model_path,
    )


if __name__ == "__main__":
    main()
