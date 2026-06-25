#!/usr/bin/env python
"""
Stage 1 of the HCT116 multi-modal SCC evaluation.

For every (scale, mark) generate intervals with the project's preprocessing logic
(manuscript/src/preprocess.py -> process_chromosome, which drops windows whose
main-diagonal NA rate is too high), then run each model (seq_chip / seq_only) and
dump the channel-averaged prediction + target matrices to disk.

Set GENOME_WIDE=True to predict over all autosomes + chrX (output -> predictions_genome/,
the held-out test-chrom predictions/ is left untouched); False for chr11/chr12 only
(output -> predictions/, consumed by 02_benchmark_scc.py / 04_distance_pearson.py).

Outputs under results/<predictions|predictions_genome>/<scale>/<mark>/:
    intervals.csv        (chrom,start,end,diag_NA_rate)
    targets.npy          (N, H, W) float32  -- shared by both model types
    pred_seq_chip.npy    (N, H, W) float32
    pred_seq_only.npy    (N, H, W) float32
"""
import os
import sys
import glob
import gc
import argparse
import numpy as np
import pandas as pd
import yaml
import torch
import warnings
from joblib import Parallel, delayed

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))
sys.path.insert(0, os.path.join(PROJ_DIR, "manuscript", "src"))

import cooler
import preprocess as pp  # manuscript/src/preprocess.py
import epifold.lighting
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import SequenceFeatureSource, BigWigFeatureSource, CoolFeatureSource

warnings.filterwarnings("ignore")

TMP_BASE = os.path.join(PROJ_DIR, "tmp", "multi-modal")

# Genome-wide vs test-chrom prediction. Genome-wide output goes to a SEPARATE dir
# so the held-out test-chrom predictions/ (used by SCC/pearson) stay untouched.
GENOME_WIDE = True
TEST_CHROMS = ["chr11", "chr12"]
ALL_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
CHROMS = ALL_CHROMS if GENOME_WIDE else TEST_CHROMS
PRED_DIR = os.path.join(SCRIPT_DIR, "results",
                        "predictions_genome" if GENOME_WIDE else "predictions")

MARKS = ["H3K27ac", "H3K27me3", "CTCF", "RNAP2", "H3K4me1"]
MODEL_TYPES = ["seq_chip", "seq_only"]

# scale -> (run-dir parent, window/span size, resolution, predict batch size)
SCALES = {
    "4M": {"base": "HCT116",        "window": 4_000_000,  "resolution": 5_000,  "batch": 2},
    "8M": {"base": "HCT116_8M_10K", "window": 8_000_000,  "resolution": 10_000, "batch": 1},
}

# Overlapping tiling for more per-interval SCC samples (~200 windows at 4M).
# Genome-wide uses coarser tiling (0.5 -> ~50% overlap) to keep runtime/disk in check;
# held-out test-chrom prediction keeps denser tiling (0.3 -> ~70% overlap).
STEP_FACTOR = 0.5 if GENOME_WIDE else 0.3
DIAG_NA_RATE = 0.1          # max fraction of zero main-diagonal bins per window

# process_chromosome() reads its threshold from the module-level `args`.
pp.args = argparse.Namespace(diag_NA_rate=DIAG_NA_RATE)


def get_best_checkpoint(run_dir):
    ckpts = glob.glob(os.path.join(run_dir, "lightning_logs", "checkpoints", "epoch*.ckpt"))
    if not ckpts:
        return None
    def _val_loss(p):
        try:
            return float(p.split("val_loss=")[-1].split("-")[0].split(".ckpt")[0])
        except (IndexError, ValueError):
            return float("inf")
    return sorted(ckpts, key=_val_loss)[0]


def read_hparams(run_dir):
    with open(os.path.join(run_dir, "lightning_logs", "hparams.yaml"), "r") as f:
        return yaml.safe_load(f)["data_params"]


def gen_intervals(cool_files, resolution, window, step):
    """Tile CHROMS via preprocess.process_chromosome (diag-NA filtering)."""
    cool_file = cool_files[0]
    cool_file = cool_file if os.path.isabs(cool_file) else os.path.join(PROJ_DIR, cool_file)
    if cool_file.endswith(".mcool"):
        clr = cooler.Cooler(f"{cool_file}::/resolutions/{resolution}")
    else:
        clr = cooler.Cooler(cool_file)
    mat = clr.matrix(balance=False, sparse=True)
    cool_names = clr.chroms()[:]["name"].tolist()
    has_chr = any(c.startswith("chr") for c in cool_names)
    sizes = {row["name"]: int(row["length"]) for _, row in clr.chroms()[:].iterrows()}

    parts = []
    for chrom in CHROMS:  # internal "chr"-prefixed convention
        cool_chrom = chrom if has_chr else chrom[3:]  # match cool naming
        if cool_chrom not in sizes:
            print(f"    {chrom} ({cool_chrom}) not in cool, skipping")
            continue
        x = pp.process_chromosome({"name": cool_chrom, "length": sizes[cool_chrom]},
                                  mat, window, step, resolution, DIAG_NA_RATE)
        x["chrom"] = chrom  # normalize back to internal convention
        parts.append(x)
    return pd.concat(parts, ignore_index=True)


def build_ds(run_dir, df):
    hp = read_hparams(run_dir)
    sources = [SequenceFeatureSource(genome=hp["genome"])]
    if hp.get("bw_files"):
        bw = [p if os.path.isabs(p) else os.path.join(PROJ_DIR, p) for p in hp["bw_files"]]
        sources.append(BigWigFeatureSource(bw, transforms=hp.get("bw_transforms")))
    cool = [p if os.path.isabs(p) else os.path.join(PROJ_DIR, p) for p in hp["cool_files"]]
    target = CoolFeatureSource(cool, resolution=hp["resolution"],
                               normalization=hp.get("target_normalization"),
                               crop_size=hp.get("target_crop_size", 0))
    return ChromatinInteractionDataset(intervals=df, input_sources=sources, target_source=target)


# --------------------------------------------------------------------------- #
# Fast parallel target extraction (joblib/loky)
# --------------------------------------------------------------------------- #
# The original `np.stack([ds[i][1]...])` was slow for two reasons: (1) it ran
# `__getitem__` in full (rebuilding a 4Mb one-hot sequence per window) instead of
# just fetching the cool matrix; (2) serial single-thread cool reads. Targets
# only depend on chrom/start/end, so we read CoolFeatureSource directly and fan
# the work out across loky workers. Each worker lazily opens its own cooler on
# first call and reuses it for subsequent windows of the same mark.
_TGT_STATE: dict = {}  # per-worker cache, keyed by (cool_files, res, norm, crop)


def _tgt_fetch(cool_files, resolution, normalization, crop_size, chrom, start, end):
    key = (tuple(cool_files), resolution, normalization, crop_size)
    state = _TGT_STATE.get(key)
    if state is None:
        src = CoolFeatureSource(list(cool_files), resolution=resolution,
                                 normalization=normalization, crop_size=crop_size)
        names = src.coolers[0].chroms()[:]["name"].tolist()
        has_chr = any(str(n).startswith("chr") for n in names)
        state = (src, has_chr)
        _TGT_STATE[key] = state
    src, has_chr = state
    cool_chrom = chrom if has_chr else chrom[3:]
    arr = src.fetch(cool_chrom, start, end, rc=False)  # (T, H, W)
    return arr.mean(axis=0).astype(np.float32)


def collect_targets(run_dir, df, n_workers=8):
    """Parallel extraction of channel-averaged contact-map targets via joblib."""
    hp = read_hparams(run_dir)
    cool = [p if os.path.isabs(p) else os.path.join(PROJ_DIR, p) for p in hp["cool_files"]]
    norm = hp.get("target_normalization")
    crop = hp.get("target_crop_size", 0)
    items = [(str(r.chrom), int(r.start), int(r.end))
             for r in df.itertuples(index=False)]
    n_workers = max(1, min(n_workers, os.cpu_count() or 1, len(items)))
    outs = Parallel(n_jobs=n_workers, backend="loky", verbose=0,
                    batch_size="auto")(
        delayed(_tgt_fetch)(cool, hp["resolution"], norm, crop, c, s, e)
        for c, s, e in items
    )
    return np.stack(outs)


def main():
    for scale, scfg in SCALES.items():
        window = scfg["window"]
        step = int(window * STEP_FACTOR)
        print(f"\n{'='*60}\nScale {scale}: window={window//10**6}Mb res={scfg['resolution']//1000}kb "
              f"step={step//10**6}Mb\n{'='*60}")

        for mark in MARKS:
            out_dir = os.path.join(PRED_DIR, scale, mark)
            os.makedirs(out_dir, exist_ok=True)

            sc_run = os.path.join(TMP_BASE, scfg["base"], mark, "seq_chip")
            if not os.path.isdir(os.path.join(sc_run, "lightning_logs")):
                print(f"  {mark}: no run dir, skipping")
                continue

            intervals_path = os.path.join(out_dir, "intervals.csv")
            if os.path.exists(intervals_path):
                df = pd.read_csv(intervals_path)
                print(f"  {mark}: {len(df)} intervals (cached)")
            else:
                hp = read_hparams(sc_run)
                df = gen_intervals(hp["cool_files"], hp["resolution"], window, step)
                df.to_csv(intervals_path, index=False)
                print(f"  {mark}: {len(df)} intervals")

            targets_path = os.path.join(out_dir, "targets.npy")
            for mtype in MODEL_TYPES:
                pred_path = os.path.join(out_dir, f"pred_{mtype}.npy")
                if os.path.exists(pred_path):
                    print(f"    {mtype}: pred already done, skipping")
                    continue

                run_dir = os.path.join(TMP_BASE, scfg["base"], mark, mtype)
                ckpt = get_best_checkpoint(run_dir)
                if ckpt is None:
                    print(f"    {mtype}: no checkpoint, skipping")
                    continue

                torch.cuda.empty_cache(); gc.collect()
                model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(ckpt).eval().cuda()
                ds = build_ds(run_dir, df)
                preds = model.predict_on_dataset(ds, batch_size=scfg["batch"],
                                                 num_workers=4, devices=[0])
                preds = preds.mean(axis=1).astype(np.float32)  # (N, H, W)
                np.save(pred_path, preds)
                print(f"    {mtype}: preds {preds.shape} saved")
                del model, ds, preds
                torch.cuda.empty_cache(); gc.collect()

            if not os.path.exists(targets_path):
                print(f"    targets: extracting (parallel)...")
                tgts = collect_targets(sc_run, df, n_workers=8)
                np.save(targets_path, tgts.astype(np.float32))
                print(f"    targets: {tgts.shape} saved")

    print(f"\nAll predictions saved under {PRED_DIR}")


if __name__ == "__main__":
    main()
