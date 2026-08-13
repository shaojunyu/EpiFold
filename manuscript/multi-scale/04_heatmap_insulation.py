#!/usr/bin/env python
"""
Compute per-heatmap insulation scores (raw ground-truth and prediction) for the
example contact-map figures, and save one CSV per figure (same basename as the
PDF). Mirrors the regions/scales used by 03_plot_heatmaps.py.
"""
import os
import sys
import glob
import gc
import numpy as np
import pandas as pd
import yaml
import torch
import warnings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

import epifold.lighting
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import SequenceFeatureSource, BigWigFeatureSource, CoolFeatureSource
from epifold.metrics import calculate_scc, insulation_score_from_matrix

warnings.filterwarnings("ignore")

MODEL_BASE = os.path.join(PROJ_DIR, "tmp", "multi-scale", "models", "v2")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results", "v2")
os.makedirs(RESULTS_DIR, exist_ok=True)

SCALES = {
    "2M":  {"window": 2000000,  "half": 1000000,  "label": "2Mb (10kb)"},
    "4M":  {"window": 4000000,  "half": 2000000,  "label": "4Mb (10kb)"},
    "8M":  {"window": 8000000,  "half": 4000000,  "label": "8Mb (10kb)"},
    "10M": {"window": 10000000, "half": 5000000,  "label": "10Mb (10kb)"},
}

# (chrom, center) -> must match the example PDFs
REGIONS = [
    ("chr11", 99_000_000),
    ("chr8", 128_000_000),
]

RESOLUTION = 10000
INSULATION_WINDOW = 10  # 10 bins * 10kb = 100kb diamond window


def get_best_checkpoint(run_dir):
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


def load_ds(run_dir, df):
    with open(os.path.join(run_dir, "lightning_logs", "hparams.yaml"), "r") as f:
        hp = yaml.safe_load(f)["data_params"]
    sources = [SequenceFeatureSource(genome=hp["genome"])]
    if hp.get("bw_files"):
        bw_paths = [p if os.path.isabs(p) else os.path.join(PROJ_DIR, p) for p in hp["bw_files"]]
        sources.append(BigWigFeatureSource(bw_paths, transforms=hp.get("bw_transforms")))
    cool_paths = [p if os.path.isabs(p) else os.path.join(PROJ_DIR, p) for p in hp["cool_files"]]
    target = CoolFeatureSource(cool_paths, resolution=hp["resolution"],
                               normalization=hp.get("target_normalization"),
                               crop_size=hp.get("target_crop_size", 0))
    return ChromatinInteractionDataset(intervals=df, input_sources=sources, target_source=target)


def main():
    # Load each model once and apply it to both regions.
    for chrom, center in REGIONS:
        records = []
        for scale_name, cfg in SCALES.items():
            run_dir = os.path.join(MODEL_BASE, f"epifold_hffc6_{scale_name.lower()}")
            ckpt = get_best_checkpoint(run_dir)
            if ckpt is None:
                print(f"  {scale_name}: no checkpoint, skipping")
                continue

            torch.cuda.empty_cache()
            gc.collect()
            model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(ckpt).eval().cuda()

            half = cfg["half"]
            start = center - half
            df = pd.DataFrame([{"chrom": chrom, "start": start, "end": center + half}])
            ds = load_ds(run_dir, df)
            pred = model.predict_on_dataset(ds, batch_size=1, num_workers=0, devices=[0])[0].mean(axis=0)
            tgt = ds[0][1].numpy().mean(axis=0)

            scc = calculate_scc(np.exp2(tgt), np.exp2(pred), h=3, max_distance=200)

            # Insulation on linear-scale contact matrices (matrices are stored as log2).
            ins_raw = insulation_score_from_matrix(np.exp2(tgt), window=INSULATION_WINDOW)
            ins_pred = insulation_score_from_matrix(np.exp2(pred), window=INSULATION_WINDOW)

            n_bins = ins_raw.shape[0]
            bin_centers = start + (np.arange(n_bins) + 0.5) * RESOLUTION

            for j in range(n_bins):
                records.append({
                    "Scale": scale_name,
                    "ScaleLabel": cfg["label"],
                    "Chrom": chrom,
                    "BinIndex": j,
                    "GenomicPosition_bp": int(bin_centers[j]),
                    "GenomicPosition_Mb": bin_centers[j] / 1e6,
                    "Insulation_raw": ins_raw[j],
                    "Insulation_pred": ins_pred[j],
                    "SCC": scc,
                })
            print(f"  {chrom}:{center} {scale_name}: {n_bins}x{n_bins}, SCC={scc:.4f}")

            del model, ds
            torch.cuda.empty_cache()
            gc.collect()

        out_csv = os.path.join(RESULTS_DIR, f"multi_scale_contact_map_{chrom}_{center}_insulation_score.csv")
        pd.DataFrame(records).to_csv(out_csv, index=False)
        print(f"Saved: {out_csv}  ({len(records)} rows)\n")


if __name__ == "__main__":
    main()
