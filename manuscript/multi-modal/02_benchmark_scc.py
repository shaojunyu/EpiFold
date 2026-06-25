#!/usr/bin/env python
"""
Analysis 1 — Performance benchmark: per-model SCC on test chromosomes.

Reads the prediction/target matrices from results/predictions/ (produced by
01_predict.py), computes per-interval HiCRep SCC for every (scale, mark,
model-type), and writes the plotting data (CSV) alongside the boxplots.

Outputs -> results/01_performance_benchmark/
    scc_per_interval.csv      (plotting data)
    scc_summary.csv
    scc_boxplot_4M.pdf, scc_boxplot_8M.pdf
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import uniform_filter
from joblib import Parallel, delayed

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))
from epifold.metrics.hicrep import sccByDiag

PRED_DIR = os.path.join(SCRIPT_DIR, "results", "predictions")
OUT_DIR = os.path.join(SCRIPT_DIR, "results", "01_performance_benchmark")
os.makedirs(OUT_DIR, exist_ok=True)

MARKS = ["H3K27ac", "H3K27me3", "CTCF", "RNAP2", "H3K4me1"]
SCALES = {"4M": "4Mb / 5kb", "8M": "8Mb / 10kb"}
MODEL_TYPES = {"seq_chip": "Seq+ChIP", "seq_only": "Seq-only"}
COLORS = {"Seq-only": "#8da0cb", "Seq+ChIP": "#fc8d62"}
# HiCRep smoothing radius h chosen per resolution (matched physical window ~25-30kb).
# Large h (e.g. 20) over-smooths fine maps and lets the distance-decay envelope
# dominate the score; these values keep the score sensitive to fine structure.
H_BY_SCALE = {"4M": 5, "8M": 3}
SCC_MAX_DIST, N_JOBS = 200, 16


def _trim(mat, nd):
    n = mat.shape[0]
    g = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    out = mat.astype(float, copy=True); out[(g >= nd) | (g == 0)] = 0.0
    return out


def _mean_filter(mat, h):
    f = uniform_filter(mat, size=2 * h + 1, mode="constant")
    n, m = mat.shape
    rf = (2 * h + 1) / (h + 1 + np.minimum(np.minimum(np.arange(n), n - 1 - np.arange(n)), h))
    cf = (2 * h + 1) / (h + 1 + np.minimum(np.minimum(np.arange(m), m - 1 - np.arange(m)), h))
    return f * np.outer(rf, cf)


def fast_scc(t, p, h, md=SCC_MAX_DIST):
    nd = min(md, t.shape[0])
    t, p = _trim(t, nd), _trim(p, nd)
    st, sp = t.sum(), p.sum()
    if st > 0: t = t / st
    if sp > 0: p = p / sp
    return sccByDiag(_mean_filter(t, h), _mean_filter(p, h), nd)


def _scc_pair(t, p, h):
    n = min(t.shape[0], p.shape[0])
    return fast_scc(np.exp2(t[:n, :n]), np.exp2(p[:n, :n]), h)


def main():
    tasks, meta = [], []
    for scale in SCALES:
        h = H_BY_SCALE[scale]
        for mark in MARKS:
            d = os.path.join(PRED_DIR, scale, mark)
            if not os.path.exists(os.path.join(d, "targets.npy")):
                continue
            tgts = np.load(os.path.join(d, "targets.npy"))
            intervals = pd.read_csv(os.path.join(d, "intervals.csv"))
            for mtype, mlabel in MODEL_TYPES.items():
                preds = np.load(os.path.join(d, f"pred_{mtype}.npy"))
                for i in range(len(preds)):
                    tasks.append((tgts[i], preds[i], h))
                    r = intervals.iloc[i]
                    meta.append({"Scale": scale, "Mark": mark, "ModelType": mlabel,
                                 "Chrom": r["chrom"], "Start": int(r["start"]),
                                 "End": int(r["end"])})
    print(f"Computing SCC for {len(tasks)} interval-model pairs ...")
    sccs = Parallel(n_jobs=N_JOBS)(delayed(_scc_pair)(t, p, h) for t, p, h in tasks)
    df = pd.DataFrame(meta); df["SCC"] = sccs
    df.to_csv(os.path.join(OUT_DIR, "scc_per_interval.csv"), index=False)

    summary = (df.groupby(["Scale", "Mark", "ModelType"])["SCC"]
                 .agg(n="count", mean="mean", std="std", median="median").reset_index())
    summary.to_csv(os.path.join(OUT_DIR, "scc_summary.csv"), index=False)
    print("\n" + summary.to_string(index=False))

    for scale, slabel in SCALES.items():
        sub = df[df["Scale"] == scale]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(x="Mark", y="SCC", data=sub, hue="ModelType", order=MARKS,
                    hue_order=["Seq-only", "Seq+ChIP"],
                    palette=[COLORS["Seq-only"], COLORS["Seq+ChIP"]])
        plt.title(f"Multi-Modal SCC Distribution ({slabel}) - HCT116", fontsize=14)
        plt.ylabel("Stratified Correlation Coefficient (SCC)")
        plt.xlabel("Epigenetic Mark"); plt.legend(title="Model")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"scc_boxplot_{scale}.pdf"),
                    format="pdf", bbox_inches="tight"); plt.close()
    print(f"\nSaved -> {OUT_DIR}")


if __name__ == "__main__":
    main()
