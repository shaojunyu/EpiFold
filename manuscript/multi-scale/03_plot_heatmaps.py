#!/usr/bin/env python
"""
Plot example heatmaps: multi-scale predictions for chr11 centered at 100Mb.
"""
import os
import sys
import glob
import gc
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
import torch
import warnings

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

import epifold.lighting
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import SequenceFeatureSource, BigWigFeatureSource, CoolFeatureSource
from epifold.metrics import calculate_scc

warnings.filterwarnings("ignore")

MODEL_BASE = os.path.join(PROJ_DIR, "tmp", "multi-scale", "models", "v2")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results", "v2")
os.makedirs(RESULTS_DIR, exist_ok=True)

SCALES = {
    "2M":  {"window": 2000000,  "half": 1000000,  "label": "2Mb (10kb)",  "batch": 4},
    "4M":  {"window": 4000000,  "half": 2000000,  "label": "4Mb (10kb)",  "batch": 2},
    "8M":  {"window": 8000000,  "half": 4000000,  "label": "8Mb (10kb)",  "batch": 1},
    "10M": {"window": 10000000, "half": 5000000,  "label": "10Mb (10kb)", "batch": 1},
}

CENTER = 128_000_000
CHROM = "chr8"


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
    results = {}
    for scale_name, cfg in SCALES.items():
        run_dir = os.path.join(MODEL_BASE, f"epifold_hffc6_{scale_name.lower()}")
        ckpt = get_best_checkpoint(run_dir)
        if ckpt is None:
            print(f"  {scale_name}: no checkpoint")
            continue
        print(f"  {scale_name}: {os.path.basename(ckpt)}")

        torch.cuda.empty_cache()
        gc.collect()

        model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(ckpt).eval().cuda()

        df = pd.DataFrame([{"chrom": CHROM, "start": CENTER - cfg["half"], "end": CENTER + cfg["half"]}])
        ds = load_ds(run_dir, df)
        pred = model.predict_on_dataset(ds, batch_size=1, num_workers=0, devices=[0])[0].mean(axis=0)
        tgt = ds[0][1].numpy().mean(axis=0)

        scc = calculate_scc(np.exp2(tgt), np.exp2(pred), h=3, max_distance=200)

        results[scale_name] = {"pred": pred, "tgt": tgt, "scc": scc}
        print(f"    SCC={scc:.4f}, matrix={pred.shape[0]}x{pred.shape[0]}")

        del model, ds
        torch.cuda.empty_cache()
        gc.collect()

    # Plot
    n = len(results)
    if n == 0:
        print("No results to plot.")
        return

    present = list(results.keys())
    sizes = [SCALES[s]["window"] // 1_000_000 for s in present]
    unit = 0.4
    fig_width = 2 * max(sizes) * unit + 3
    fig_height = sum(sizes) * unit + 1.2

    fig, axes = plt.subplots(n, 2, figsize=(fig_width, fig_height),
                              gridspec_kw={"height_ratios": sizes}, dpi=150)
    if n == 1:
        axes = np.array([axes])

    fig.suptitle(f"Multi-Scale Contact Maps ({CHROM}:{CENTER}) - HFFc6 Micro-C",
                 fontsize=13)

    last_im = None

    for i, scale_name in enumerate(present):
        tgt = results[scale_name]["tgt"]
        pred = results[scale_name]["pred"]
        scc = results[scale_name]["scc"]
        label = SCALES[scale_name]["label"]
        half = SCALES[scale_name]["half"]
        vmax = 6

        ax_gt = axes[i][0]
        ax_gt.imshow(tgt, cmap="Reds", vmin=0, vmax=vmax)
        ax_gt.set_title(f"{label} - Ground Truth", fontsize=10)
        ax_gt.set_xticks([])
        ax_gt.set_yticks([])

        start_mb = (CENTER - half) / 1e6
        end_mb = (CENTER + half) / 1e6
        region_str = f"{CHROM}:{start_mb:.1f}-{end_mb:.1f}Mb"
        ax_gt.set_ylabel(region_str, fontsize=8, rotation=90, labelpad=2, va="center")

        ax_pr = axes[i][1]
        im = ax_pr.imshow(pred, cmap="Reds", vmin=0, vmax=vmax)
        ax_pr.set_title(f"{label} - Prediction (SCC={scc:.3f})", fontsize=10)
        ax_pr.set_xticks([])
        ax_pr.set_yticks([])

        # Store the last im for a shared colorbar
        last_im = im

    # Single colorbar on the right
    cbar_ax = fig.add_axes([0.91, 0.08, 0.015, 0.84])
    fig.colorbar(last_im, cax=cbar_ax)

    plt.tight_layout(rect=[0.08, 0, 0.90, 0.92])

    pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_contact_map_{CHROM}_{CENTER}.pdf")
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    print(f"\nSaved: {pdf_path}")
    plt.close()


if __name__ == "__main__":
    main()
