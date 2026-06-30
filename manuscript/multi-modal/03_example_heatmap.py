#!/usr/bin/env python
"""
Analysis 2 — Example heatmaps: concrete model predictions for example regions.

For each example region and each mark, plot Target | Seq-only | Seq+ChIP
(with per-prediction SCC) and a per-row colorbar.  One figure per region.

Regions:
    8M/10kb model: chr8:123-131 Mb
    4M/5kb  model: chr8:125-129 Mb

Outputs -> results/02_example_heatmap/
    heatmap_<scale>_<chrom>_<start>-<end>Mb.pdf
    example_heatmap_scc.csv      (SCC values shown in the figures)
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
from matplotlib.colors import LinearSegmentedColormap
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

TMP_BASE = os.path.join(PROJ_DIR, "tmp", "multi-modal")
OUT_DIR = os.path.join(SCRIPT_DIR, "results", "03_example_heatmap")
os.makedirs(OUT_DIR, exist_ok=True)

MARKS = ["H3K27ac", "H3K27me3", "CTCF", "RNAP2", "H3K4me1"]
MODEL_TYPES = [("seq_only", "Seq-only"), ("seq_chip", "Seq+ChIP")]
VMAX = {"H3K27ac": 3.0, "H3K27me3": 2.0, "CTCF": 1.0, "RNAP2": 0.8, "H3K4me1": 0.8}
# HiCRep smoothing radius h per resolution (see 02_benchmark_scc.py rationale).
H_BY_SCALE = {"4M": 5, "8M": 3}
CMAP = LinearSegmentedColormap.from_list(
    "epifold_reds",
    ["#FFFFFF", "#FFDFDF", "#FF7575", "#FF2626", "#F70000"])

# (scale label, run-dir base, chrom, start, end)
REGIONS = [
    ("8M", "HCT116_8M_10K", "chr8", 123_000_000, 131_000_000),
    ("4M", "HCT116",        "chr8", 125_000_000, 129_000_000),
]


def get_best_checkpoint(run_dir):
    ckpts = glob.glob(os.path.join(run_dir, "lightning_logs", "checkpoints", "epoch*.ckpt"))
    if not ckpts:
        return None
    def _vl(p):
        try:
            return float(p.split("val_loss=")[-1].split("-")[0].split(".ckpt")[0])
        except (IndexError, ValueError):
            return float("inf")
    return sorted(ckpts, key=_vl)[0]


def load_ds(run_dir, df):
    with open(os.path.join(run_dir, "lightning_logs", "hparams.yaml")) as f:
        hp = yaml.safe_load(f)["data_params"]
    sources = [SequenceFeatureSource(genome=hp["genome"])]
    if hp.get("bw_files"):
        bw = [p if os.path.isabs(p) else os.path.join(PROJ_DIR, p) for p in hp["bw_files"]]
        sources.append(BigWigFeatureSource(bw, transforms=hp.get("bw_transforms")))
    cool = [p if os.path.isabs(p) else os.path.join(PROJ_DIR, p) for p in hp["cool_files"]]
    target = CoolFeatureSource(cool, resolution=hp["resolution"],
                               normalization=hp.get("target_normalization"),
                               crop_size=hp.get("target_crop_size", 0))
    return ChromatinInteractionDataset(intervals=df, input_sources=sources, target_source=target)


def main():
    scc_rows = []
    for scale, base, chrom, start, end in REGIONS:
        df = pd.DataFrame([{"chrom": chrom, "start": start, "end": end}])
        region_str = f"{chrom}:{start/1e6:.0f}-{end/1e6:.0f}Mb"
        n = len(MARKS)
        fig, axes = plt.subplots(n, 4, figsize=(13, 4 * n), dpi=150,
                                 gridspec_kw={"width_ratios": [1, 1, 1, 0.05]})
        res_kb = 5 if scale == "4M" else 10
        fig.suptitle(f"HCT116 {scale}/{res_kb}kb Models — {region_str}",
                     fontsize=15, fontweight="bold")

        for r, mark in enumerate(MARKS):
            tgt, preds = None, {}
            for mtype, mlabel in MODEL_TYPES:
                run_dir = os.path.join(TMP_BASE, base, mark, mtype)
                ckpt = get_best_checkpoint(run_dir)
                if ckpt is None:
                    print(f"  {scale}/{mark}/{mtype}: no checkpoint"); continue
                torch.cuda.empty_cache(); gc.collect()
                model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(ckpt).eval().cuda()
                ds = load_ds(run_dir, df)
                pred = model.predict_on_dataset(ds, batch_size=1, num_workers=0,
                                                devices=[0])[0].mean(axis=0)
                if tgt is None:
                    tgt = ds[0][1].numpy().mean(axis=0)
                m = min(pred.shape[0], tgt.shape[0])
                scc = calculate_scc(np.exp2(tgt[:m, :m]), np.exp2(pred[:m, :m]),
                                    h=H_BY_SCALE[scale], max_distance=200)
                preds[mtype] = (pred, scc)
                scc_rows.append({"Scale": scale, "Region": region_str, "Mark": mark,
                                 "ModelType": mlabel, "SCC": scc})
                print(f"  {scale} {mark} {mtype}: SCC={scc:.3f}")
                del model, ds; torch.cuda.empty_cache(); gc.collect()

            vmax = VMAX[mark]
            ax = axes[r][0]
            if tgt is not None:
                ax.imshow(tgt, cmap=CMAP, vmin=0, vmax=vmax, origin="upper")
            ax.set_ylabel(mark, fontsize=12, fontweight="bold")
            ax.set_title(f"{mark} Target", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

            last_im = ax.images[0] if ax.images else None
            for c, (mtype, mlabel) in enumerate(MODEL_TYPES, start=1):
                ax = axes[r][c]; ax.set_xticks([]); ax.set_yticks([])
                if mtype in preds:
                    pred, scc = preds[mtype]
                    last_im = ax.imshow(pred, cmap=CMAP, vmin=0, vmax=vmax, origin="upper")
                    ax.set_title(f"{mlabel} (SCC={scc:.3f})", fontsize=10)
            cax = axes[r][3]
            if last_im is not None:
                fig.colorbar(last_im, cax=cax)
            else:
                cax.axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        out = os.path.join(OUT_DIR,
                           f"heatmap_{scale}_{chrom}_{start//10**6}-{end//10**6}Mb.pdf")
        plt.savefig(out, format="pdf", bbox_inches="tight"); plt.close()
        print(f"Saved: {out}")

    pd.DataFrame(scc_rows).to_csv(os.path.join(OUT_DIR, "example_heatmap_scc.csv"), index=False)
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
