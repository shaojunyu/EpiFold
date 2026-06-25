#!/usr/bin/env python
"""
Analysis 3 — Distance-stratified Pearson correlation.

For every (scale, mark, model-type), pool all entries at each diagonal offset d
across intervals and compute the Pearson correlation between predicted and target
log2 contacts at that genomic distance.  Compares Seq-only vs Seq+ChIP.

Outputs -> results/03_distance_stratified_pearson/
    distance_pearson.csv      (plotting data: Scale,Mark,ModelType,Distance_bp,Pearson,N)
    distance_pearson_4M.pdf, distance_pearson_8M.pdf
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PRED_DIR = os.path.join(SCRIPT_DIR, "results", "predictions")
OUT_DIR = os.path.join(SCRIPT_DIR, "results", "03_distance_stratified_pearson")
os.makedirs(OUT_DIR, exist_ok=True)

MARKS = ["H3K27ac", "H3K27me3", "CTCF", "RNAP2", "H3K4me1"]
SCALES = {"4M": {"res": 5_000, "label": "4Mb / 5kb"},
          "8M": {"res": 10_000, "label": "8Mb / 10kb"}}
MODEL_TYPES = {"seq_chip": "Seq+ChIP", "seq_only": "Seq-only"}
COLORS = {"Seq-only": "#8da0cb", "Seq+ChIP": "#fc8d62"}
MAX_DIST = 200
MIN_POINTS = 50


def pooled_dist_pearson(targets, preds, max_dist):
    n_bins = targets.shape[1]
    nd = min(max_dist, n_bins)
    corr = np.full(nd, np.nan); ns = np.zeros(nd, dtype=np.int64)
    for d in range(1, nd):
        dt = np.diagonal(targets, offset=d, axis1=1, axis2=2).ravel()
        dp = np.diagonal(preds, offset=d, axis1=1, axis2=2).ravel()
        m = np.isfinite(dt) & np.isfinite(dp)
        if m.sum() >= MIN_POINTS and np.std(dt[m]) > 0 and np.std(dp[m]) > 0:
            corr[d] = pearsonr(dt[m], dp[m])[0]; ns[d] = int(m.sum())
    return corr, ns


def main():
    rows = []
    for scale, scfg in SCALES.items():
        res = scfg["res"]
        for mark in MARKS:
            d = os.path.join(PRED_DIR, scale, mark)
            if not os.path.exists(os.path.join(d, "targets.npy")):
                continue
            tgts = np.load(os.path.join(d, "targets.npy"))
            for mtype, mlabel in MODEL_TYPES.items():
                preds = np.load(os.path.join(d, f"pred_{mtype}.npy"))
                corr, ns = pooled_dist_pearson(tgts, preds, MAX_DIST)
                for dd in range(1, len(corr)):
                    rows.append({"Scale": scale, "Mark": mark, "ModelType": mlabel,
                                 "Distance_bp": dd * res, "Pearson": corr[dd],
                                 "N": int(ns[dd])})
            print(f"  {scale} {mark}: done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "distance_pearson.csv"), index=False)

    for scale, scfg in SCALES.items():
        sub = df[df["Scale"] == scale]
        if sub.empty:
            continue
        fig, axes = plt.subplots(1, len(MARKS), figsize=(4 * len(MARKS), 4), sharey=True)
        for ax, mark in zip(axes, MARKS):
            for mtype in ["Seq-only", "Seq+ChIP"]:
                g = sub[(sub.Mark == mark) & (sub.ModelType == mtype)].dropna(subset=["Pearson"])
                ax.plot(g["Distance_bp"] / 1e6, g["Pearson"], color=COLORS[mtype],
                        label=mtype, lw=1.6)
            ax.set_title(mark, fontsize=11); ax.set_xlabel("Genomic distance (Mb)")
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Pearson (pooled per diagonal)")
        axes[-1].legend(fontsize=8)
        fig.suptitle(f"Distance-stratified contact Pearson ({scfg['label']}) - HCT116",
                     fontsize=14)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.savefig(os.path.join(OUT_DIR, f"distance_pearson_{scale}.pdf"),
                    format="pdf", bbox_inches="tight"); plt.close()
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
