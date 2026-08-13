#!/usr/bin/env python
"""
Multi-Scale EpiFold Prediction Script for HFFc6 Micro-C
Saves predictions and targets as numpy files to results/predictions/

Scales: 2M, 4M, 8M, 10M (all at 10kb resolution)
"""
import os
import sys
import glob
import gc
import warnings
import numpy as np
import pandas as pd
import yaml
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset

# Setup paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

import epifold.lighting
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import SequenceFeatureSource, BigWigFeatureSource, CoolFeatureSource
from epifold.utils import five_fold_config, HG38_CHROM_SIZES

warnings.filterwarnings("ignore")

# --- Configuration ---
CELL_TYPE = "HFFc6"
MODEL_BASE = os.path.join(PROJ_DIR, "tmp", "multi-scale", "models", "v2")
PRED_DIR = os.path.join(SCRIPT_DIR, "results", "v2", "predictions")
os.makedirs(PRED_DIR, exist_ok=True)

SCALE_CONFIGS = {
    "2M":  {"window_size": 2000000,  "step_size": 500000,   "resolution": 10000,
             "label": "2Mb_10kb",  "batch_size": 4},
    "4M":  {"window_size": 4000000,  "step_size": 1000000,  "resolution": 10000,
             "label": "4Mb_10kb",  "batch_size": 2},
    "8M":  {"window_size": 8000000,  "step_size": 2000000,  "resolution": 10000,
             "label": "8Mb_10kb",  "batch_size": 1},
    "10M": {"window_size": 10000000, "step_size": 2500000,  "resolution": 10000,
             "label": "10Mb_10kb", "batch_size": 1},
}

FOLD = "fold0"
test_chroms = five_fold_config(FOLD)["test_chroms"]


def generate_test_intervals(chromosomes, window_size, step_size, resolution):
    intervals = []
    for chrom in chromosomes:
        chrom_len = HG38_CHROM_SIZES[chrom]
        starts = np.arange(0, chrom_len - window_size, step_size)
        starts = (starts // resolution) * resolution
        starts = np.unique(starts)
        for s in starts:
            e = s + window_size
            if e <= chrom_len:
                intervals.append({"chrom": chrom, "start": int(s), "end": int(e)})
    return pd.DataFrame(intervals)


def get_best_checkpoint(run_dir):
    """Select checkpoint with minimum val_loss"""
    ckpt_dir = os.path.join(run_dir, "lightning_logs", "checkpoints")
    ckpts = glob.glob(os.path.join(ckpt_dir, "epoch*.ckpt"))
    if not ckpts:
        return None
    def _val_loss(p):
        try:
            return float(p.split("val_loss=")[-1].split("-")[0].split(".ckpt")[0])
        except (IndexError, ValueError):
            return float("inf")
    return sorted(ckpts, key=_val_loss)[0]


def load_hparams_ds(run_dir, df):
    with open(os.path.join(run_dir, "lightning_logs", "hparams.yaml"), "r") as f:
        hp = yaml.safe_load(f)["data_params"]

    sources = [SequenceFeatureSource(genome=hp["genome"])]
    if hp.get("bw_files"):
        bw_paths = []
        for p in hp["bw_files"]:
            bw_paths.append(p if os.path.isabs(p) else os.path.join(PROJ_DIR, p))
        sources.append(BigWigFeatureSource(bw_paths, transforms=hp.get("bw_transforms")))

    cool_paths = []
    for p in hp["cool_files"]:
        cool_paths.append(p if os.path.isabs(p) else os.path.join(PROJ_DIR, p))
    target = CoolFeatureSource(
        cool_paths,
        resolution=hp["resolution"],
        normalization=hp.get("target_normalization"),
        crop_size=hp.get("target_crop_size", 0),
    )
    return ChromatinInteractionDataset(intervals=df, input_sources=sources, target_source=target)


class _TargetOnlyDataset(TorchDataset):
    def __init__(self, src_ds):
        self._ds = src_ds
    def __len__(self):
        return len(self._ds)
    def __getitem__(self, idx):
        interval = self._ds.intervals.iloc[idx]
        chrom = str(interval.chrom)
        cool_chrom = self._ds._to_cool_chrom(chrom)
        start, end = int(interval.start), int(interval.end)
        return self._ds._fetch_target(cool_chrom, start, end, apply_rc=False)


def main():
    print(f"Test chromosomes: {test_chroms}")
    print(f"Prediction output dir: {PRED_DIR}\n")

    # Generate intervals for all scales
    intervals_all = {}
    for scale_name, cfg in SCALE_CONFIGS.items():
        df_int = generate_test_intervals(
            test_chroms, cfg["window_size"], cfg["step_size"], cfg["resolution"]
        )
        intervals_all[scale_name] = df_int
        print(f"{scale_name}: {len(df_int)} test intervals generated")

    # Predict for each scale
    for scale_name in ["2M", "4M", "8M", "10M"]:
        cfg = SCALE_CONFIGS[scale_name]
        run_dir = os.path.join(MODEL_BASE, f"epifold_hffc6_{scale_name.lower()}")
        ckpt = get_best_checkpoint(run_dir)

        if ckpt is None:
            print(f"\n{scale_name}: No checkpoint found, skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"{scale_name} ({cfg['label']}): {os.path.basename(ckpt)}")
        print(f"  {len(intervals_all[scale_name])} intervals, batch_size={cfg['batch_size']}")
        print(f"{'='*60}")

        torch.cuda.empty_cache()
        gc.collect()

        model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(ckpt).eval().cuda()
        ds = load_hparams_ds(run_dir, intervals_all[scale_name])

        print("  Predicting...")
        preds = model.predict_on_dataset(ds, batch_size=cfg["batch_size"], num_workers=4, devices=[0])

        print("  Extracting targets...")
        target_loader = DataLoader(
            _TargetOnlyDataset(ds), batch_size=cfg["batch_size"], num_workers=4, shuffle=False
        )
        targets = np.concatenate([y.numpy() for y in target_loader], axis=0)

        print(f"  preds shape: {preds.shape}, targets shape: {targets.shape}")

        np.save(os.path.join(PRED_DIR, f"preds_{scale_name}.npy"), preds)
        np.save(os.path.join(PRED_DIR, f"targets_{scale_name}.npy"), targets)
        intervals_all[scale_name].to_csv(
            os.path.join(PRED_DIR, f"intervals_{scale_name}.csv"), index=False
        )
        print(f"  Saved to {PRED_DIR}")

        del model, ds, target_loader, preds, targets
        torch.cuda.empty_cache()
        gc.collect()

    print(f"\n{'='*60}")
    print("Predictions complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
