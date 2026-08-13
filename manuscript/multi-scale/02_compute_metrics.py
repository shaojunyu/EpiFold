#!/usr/bin/env python
"""
Multi-Scale EpiFold Metric Computation Script
Loads saved predictions/targets and computes SCC, distance-stratified correlation,
training curves, and generates all plots.

Run after 01_predict.py completes.
"""
import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from tqdm import tqdm
from joblib import Parallel, delayed
from scipy.stats import pearsonr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

import epifold.metrics

warnings.filterwarnings("ignore")

# --- Configuration ---
CELL_TYPE = "HFFc6"
MODEL_BASE = os.path.join(PROJ_DIR, "tmp", "multi-scale", "models", "v2")
PRED_DIR = os.path.join(SCRIPT_DIR, "results", "v2", "predictions")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results", "v2")
os.makedirs(RESULTS_DIR, exist_ok=True)

SCALE_CONFIGS = {
    "2M":  {"window_size": 2000000,  "resolution": 10000, "label": "2Mb (10kb)"},
    "4M":  {"window_size": 4000000,  "resolution": 10000, "label": "4Mb (10kb)"},
    "8M":  {"window_size": 8000000,  "resolution": 10000, "label": "8Mb (10kb)"},
    "10M": {"window_size": 10000000, "resolution": 10000, "label": "10Mb (10kb)"},
}

# HiCRep smoothing radius. At 10kb, h=3 (~±30kb) keeps the score sensitive to
# fine structure; large h (e.g. 20, ±200kb) lets the distance-decay envelope
# dominate. Matched to the multi-modal module's 10kb setting for consistency.
SCC_H = 3
SCC_MAX_DIST = 200
N_JOBS = 8

SCALE_ORDER = ["2M", "4M", "8M", "10M"]
COLORS = {"2M": "#66c2a5", "4M": "#fc8d62", "8M": "#8da0cb", "10M": "#e78ac3"}


# =====================================================================
# Load saved predictions and targets
# =====================================================================
print("Loading saved predictions and targets...")
results = {}

for scale_name in SCALE_ORDER:
    preds_path = os.path.join(PRED_DIR, f"preds_{scale_name}.npy")
    targets_path = os.path.join(PRED_DIR, f"targets_{scale_name}.npy")

    if not os.path.exists(preds_path) or not os.path.exists(targets_path):
        print(f"  {scale_name}: files not found, skipping.")
        continue

    preds = np.load(preds_path)      # (N, C, H, W) or (N, H, W)
    targets = np.load(targets_path)  # (N, C, H, W) or (N, H, W)

    if preds.ndim == 4:
        preds = preds.mean(axis=1)
    if targets.ndim == 4:
        targets = targets.mean(axis=1)

    results[scale_name] = {"preds_all": preds, "targets_all": targets}
    print(f"  {scale_name}: {len(preds)} intervals, pred shape {preds.shape}")


# =====================================================================
# 1. SCC Calculation
# =====================================================================
print(f"\n{'='*60}")
print(f"1. Computing SCC (h={SCC_H}, max_dist={SCC_MAX_DIST})")
print(f"{'='*60}")

for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    targets = results[scale_name]["targets_all"]
    preds = results[scale_name]["preds_all"]
    n = len(targets)

    print(f"\n  {scale_name} ({n} intervals)...")

    gen = Parallel(n_jobs=N_JOBS, return_as="generator")(
        delayed(epifold.metrics.calculate_scc)(
            np.exp2(targets[i].squeeze()),
            np.exp2(preds[i].squeeze()),
            h=SCC_H,
            max_distance=SCC_MAX_DIST,
        )
        for i in range(n)
    )
    scc_list = list(tqdm(gen, total=n, desc=f"  SCC ({scale_name})"))
    mean_scc = np.nanmean(scc_list)
    median_scc = np.nanmedian(scc_list)
    std_scc = np.nanstd(scc_list)

    results[scale_name]["scc_list"] = scc_list
    results[scale_name]["mean_scc"] = mean_scc
    results[scale_name]["median_scc"] = median_scc
    results[scale_name]["std_scc"] = std_scc

    print(f"    Mean: {mean_scc:.4f}, Median: {median_scc:.4f}, Std: {std_scc:.4f}")


# =====================================================================
# 2. Distance-stratified correlation
# =====================================================================
# 2. Distance-stratified correlation (using log2 values for better dynamic range)
# =====================================================================
print(f"\n{'='*60}")
print("2. Distance-stratified correlation")
print(f"{'='*60}")

dist_strat = {}

# Minimum pooled sample size required to report a correlation at a given distance.
DIST_MIN_POINTS = 50


def _pooled_dist_strat_corrs(targets, preds, max_dist):
    """Distance-stratified Pearson, pooled across ALL intervals.

    For each diagonal offset d, gather every off-diagonal entry at separation d
    from every interval into a single (pred, target) vector pair and compute one
    Pearson. Because the windows are tiled with 4x overlap (see 01_predict.py),
    each genomic separation is covered by many positions genome-wide, so the
    estimate stays stable even far from the diagonal -- unlike a per-interval
    Pearson, where the d-th diagonal of an N x N matrix has only N - d points.

    Returns (corrs, ns): correlation and pooled sample size per distance.
    """
    n_bins = targets.shape[1]
    corrs = np.full(max_dist, np.nan)
    ns = np.zeros(max_dist, dtype=np.int64)
    for d in range(max_dist):
        if n_bins - d < 2:
            break
        # (N_intervals, n_bins - d) -> flat pooled vector
        dp = np.diagonal(preds, offset=d, axis1=1, axis2=2).ravel()
        dt = np.diagonal(targets, offset=d, axis1=1, axis2=2).ravel()
        mask = np.isfinite(dp) & np.isfinite(dt)
        m = int(mask.sum())
        if m >= 2 and np.std(dp[mask]) > 0 and np.std(dt[mask]) > 0:
            r, _ = pearsonr(dp[mask], dt[mask])
            corrs[d] = r
            ns[d] = m
    return corrs, ns


for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    targets = np.asarray([t.squeeze() for t in results[scale_name]["targets_all"]])
    preds = np.asarray([p.squeeze() for p in results[scale_name]["preds_all"]])
    n = len(targets)
    n_bins = targets.shape[1]
    max_dist = n_bins - 1

    print(f"\n  {scale_name} ({n} intervals, {n_bins}x{n_bins}, max_dist={max_dist})...")

    mean_corrs, n_pooled = _pooled_dist_strat_corrs(targets, preds, max_dist)

    # Fisher z-transform 95% CI from the pooled sample size, mapped back to r-space.
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.arctanh(np.clip(mean_corrs, -0.9999, 0.9999))
        se_z = 1.0 / np.sqrt(np.maximum(n_pooled - 3, 1))
        corr_low = np.tanh(z - 1.96 * se_z)
        corr_high = np.tanh(z + 1.96 * se_z)
    # Symmetric half-width for the existing fill_between plotting code.
    sem_corrs = (corr_high - corr_low) / 2.0
    sem_corrs[~np.isfinite(sem_corrs)] = np.nan

    genomic_dists = np.arange(max_dist) * SCALE_CONFIGS[scale_name]["resolution"]

    good_mask = n_pooled >= DIST_MIN_POINTS

    dist_strat[scale_name] = {
        "distances": genomic_dists[good_mask],
        "mean_corr": mean_corrs[good_mask],
        "sem_corr": sem_corrs[good_mask],
        "n_points": n_pooled[good_mask],
    }
    last_mb = genomic_dists[good_mask][-1] / 1e6 if good_mask.any() else 0.0
    corr_100kb = mean_corrs[10] if max_dist > 10 else np.nan
    print(f"    Max dist: {last_mb:.1f}Mb, Corr@100kb: {corr_100kb:.4f}, "
          f"pooled n@max: {n_pooled[good_mask][-1] if good_mask.any() else 0}")


# =====================================================================
# 2b. Distance-stratified SCC (per-diagonal HiCRep correlation, pooled)
# =====================================================================
# Same pooling idea as section 2, but each matrix is first run through the
# SCC preprocessing pipeline (exp2 -> drop main diagonal -> normalise to sum 1
# -> h x h mean filter, identical to epifold.metrics.calculate_scc), then the
# per-diagonal Pearson (HiCRep's rhoD) is pooled across all intervals.
print(f"\n{'='*60}")
print(f"2b. Distance-stratified SCC (h={SCC_H}, pooled across intervals)")
print(f"{'='*60}")

from scipy.ndimage import uniform_filter


def _scc_border_correction(n, h):
    """Vectorised version of the per-pixel border normalisation in
    epifold.metrics.hicrep.meanFilter (returns the (n, n) correction grid)."""
    idx = np.arange(n)
    dist = np.minimum(idx, n - 1 - idx)
    nDim = h + 1 + np.minimum(dist, h)
    a = (2 * h + 1) / nDim
    return np.outer(a, a)


def _scc_preprocess(mat_log2, h, corr2d):
    """exp2 -> drop main diagonal -> normalise -> h x h mean filter."""
    m = np.exp2(mat_log2).astype(np.float64)
    np.fill_diagonal(m, 0.0)
    s = m.sum()
    if s > 0:
        m /= s
    if h > 0:
        m = uniform_filter(m, size=2 * h + 1, mode="constant") * corr2d
    return m.astype(np.float32)


scc_strat = {}

for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    targets = np.asarray([t.squeeze() for t in results[scale_name]["targets_all"]])
    preds = np.asarray([p.squeeze() for p in results[scale_name]["preds_all"]])
    n = len(targets)
    n_bins = targets.shape[1]
    max_dist = n_bins - 1

    print(f"\n  {scale_name} ({n} intervals, {n_bins}x{n_bins})...")

    corr2d = _scc_border_correction(n_bins, SCC_H)
    proc_t = np.empty((n, n_bins, n_bins), dtype=np.float32)
    proc_p = np.empty((n, n_bins, n_bins), dtype=np.float32)
    for i in tqdm(range(n), desc=f"  SCC preprocess ({scale_name})"):
        proc_t[i] = _scc_preprocess(targets[i], SCC_H, corr2d)
        proc_p[i] = _scc_preprocess(preds[i], SCC_H, corr2d)

    scc_corrs, scc_n = _pooled_dist_strat_corrs(proc_t, proc_p, max_dist)

    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.arctanh(np.clip(scc_corrs, -0.9999, 0.9999))
        se_z = 1.0 / np.sqrt(np.maximum(scc_n - 3, 1))
        sem_scc = (np.tanh(z + 1.96 * se_z) - np.tanh(z - 1.96 * se_z)) / 2.0
    sem_scc[~np.isfinite(sem_scc)] = np.nan

    genomic_dists = np.arange(max_dist) * SCALE_CONFIGS[scale_name]["resolution"]
    good_mask = scc_n >= DIST_MIN_POINTS

    scc_strat[scale_name] = {
        "distances": genomic_dists[good_mask],
        "mean_corr": scc_corrs[good_mask],
        "sem_corr": sem_scc[good_mask],
        "n_points": scc_n[good_mask],
    }
    corr_100kb = scc_corrs[10] if max_dist > 10 else np.nan
    last_mb = genomic_dists[good_mask][-1] / 1e6 if good_mask.any() else 0.0
    print(f"    Max dist: {last_mb:.1f}Mb, SCC@100kb: {corr_100kb:.4f}")

    del proc_t, proc_p


# =====================================================================
# 3. Summary table
# =====================================================================
print(f"\n{'='*60}")
print("3. Summary Metrics")
print(f"{'='*60}")

records = []
for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    r = results[scale_name]
    records.append({
        "Scale": SCALE_CONFIGS[scale_name]["label"],
        "Window_Mb": SCALE_CONFIGS[scale_name]["window_size"] // 1_000_000,
        "Resolution_kb": SCALE_CONFIGS[scale_name]["resolution"] // 1_000,
        "n_intervals": len(r["targets_all"]),
        "Mean_SCC": round(r["mean_scc"], 4),
        "Median_SCC": round(r["median_scc"], 4),
        "Std_SCC": round(r["std_scc"], 4),
    })

df_metrics = pd.DataFrame(records)
print(df_metrics.to_string(index=False))
df_metrics.to_csv(os.path.join(RESULTS_DIR, "multi_scale_metrics_summary.csv"), index=False)


# =====================================================================
# 4. SCC Box Plot
# =====================================================================
print(f"\n{'='*60}")
print("4. SCC Box Plot")
print(f"{'='*60}")

import seaborn as sns

box_data = []
for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    label = SCALE_CONFIGS[scale_name]["label"]
    for scc in results[scale_name]["scc_list"]:
        if not np.isnan(scc):
            box_data.append({"Scale": label, "SCC": scc})

if box_data:
    df_box = pd.DataFrame(box_data)
    df_box.to_csv(os.path.join(RESULTS_DIR, f"multi_scale_scc_data_{CELL_TYPE}.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    palette = [COLORS[s] for s in SCALE_ORDER if s in results]
    sns.boxplot(x="Scale", y="SCC", data=df_box, palette=palette, hue="Scale", legend=False)
    plt.title(f"Multi-Scale SCC Distribution ({CELL_TYPE} Micro-C)", fontsize=14)
    plt.ylabel("Stratified Correlation Coefficient (SCC)")
    plt.xlabel("Scale")
    plt.tight_layout()
    pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_scc_boxplot_{CELL_TYPE}.pdf")
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    print(f"  Saved: {pdf_path}")
    plt.close()


# =====================================================================
# 5. Distance-stratified correlation plot
# =====================================================================
print(f"\n{'='*60}")
print("5. Distance-stratified correlation plots")
print(f"{'='*60}")

PLOT_SKIP = 3  # skip first 3 diagonals (ligation artifacts) in plots only

# Full range
fig, ax = plt.subplots(figsize=(12, 6))
for scale_name in SCALE_ORDER:
    if scale_name not in dist_strat:
        continue
    ds = dist_strat[scale_name]
    dists_kb = ds["distances"][PLOT_SKIP:] / 1000.0
    ax.plot(dists_kb, ds["mean_corr"][PLOT_SKIP:], color=COLORS[scale_name],
            label=SCALE_CONFIGS[scale_name]["label"], linewidth=1.5)
    ax.fill_between(dists_kb,
                    ds["mean_corr"][PLOT_SKIP:] - ds["sem_corr"][PLOT_SKIP:],
                    ds["mean_corr"][PLOT_SKIP:] + ds["sem_corr"][PLOT_SKIP:],
                    color=COLORS[scale_name], alpha=0.15)
ax.set_xlabel("Genomic Distance (kb)", fontsize=12)
ax.set_ylabel("Pearson Correlation", fontsize=12)
ax.set_title(f"Distance-Stratified Correlation ({CELL_TYPE} Micro-C)", fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, None)
ax.set_ylim(0, 1.05)
plt.tight_layout()
pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_distance_stratified_corr_{CELL_TYPE}.pdf")
plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
print(f"  Saved: {pdf_path}")
plt.close()

# Zoomed (first 2Mb)
fig, ax = plt.subplots(figsize=(12, 6))
for scale_name in SCALE_ORDER:
    if scale_name not in dist_strat:
        continue
    ds = dist_strat[scale_name]
    dists_kb = ds["distances"] / 1000.0
    mask = (dists_kb >= PLOT_SKIP * 10) & (dists_kb <= 2000)
    ax.plot(dists_kb[mask], ds["mean_corr"][mask], color=COLORS[scale_name],
            label=SCALE_CONFIGS[scale_name]["label"], linewidth=1.5)
    ax.fill_between(dists_kb[mask],
                    ds["mean_corr"][mask] - ds["sem_corr"][mask],
                    ds["mean_corr"][mask] + ds["sem_corr"][mask],
                    color=COLORS[scale_name], alpha=0.15)
ax.set_xlabel("Genomic Distance (kb)", fontsize=12)
ax.set_ylabel("Pearson Correlation", fontsize=12)
ax.set_title(f"Distance-Stratified Correlation (Zoom < 2Mb) - {CELL_TYPE} Micro-C", fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 2000)
plt.tight_layout()
pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_distance_stratified_corr_zoom_{CELL_TYPE}.pdf")
plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
print(f"  Saved: {pdf_path}")
plt.close()

# Save distance-stratified correlation data for R
dist_strat_records = []
for scale_name in SCALE_ORDER:
    if scale_name not in dist_strat:
        continue
    ds = dist_strat[scale_name]
    for i in range(len(ds["distances"])):
        dist_strat_records.append({
            "Scale": SCALE_CONFIGS[scale_name]["label"],
            "GenomicDistance_Mb": ds["distances"][i] / 1e6,
            "Pearson": ds["mean_corr"][i],
            "PearsonLower": ds["mean_corr"][i] - ds["sem_corr"][i],
            "PearsonUpper": ds["mean_corr"][i] + ds["sem_corr"][i],
            "N_points": ds["n_points"][i],
        })
df_dist_strat = pd.DataFrame(dist_strat_records)
df_dist_strat.to_csv(os.path.join(RESULTS_DIR, f"multi_scale_distance_stratified_corr_data_{CELL_TYPE}.csv"), index=False)
print(f"  Data saved: multi_scale_distance_stratified_corr_data_{CELL_TYPE}.csv")

# Small distance zoom (< 500kb)
fig, ax = plt.subplots(figsize=(12, 6))
for scale_name in SCALE_ORDER:
    if scale_name not in dist_strat:
        continue
    ds = dist_strat[scale_name]
    dists_kb = ds["distances"] / 1000.0
    mask = (dists_kb >= PLOT_SKIP * 10) & (dists_kb <= 500)
    ax.plot(dists_kb[mask], ds["mean_corr"][mask], color=COLORS[scale_name],
            label=SCALE_CONFIGS[scale_name]["label"], linewidth=1.5)
    ax.fill_between(dists_kb[mask],
                    ds["mean_corr"][mask] - ds["sem_corr"][mask],
                    ds["mean_corr"][mask] + ds["sem_corr"][mask],
                    color=COLORS[scale_name], alpha=0.15)
ax.set_xlabel("Genomic Distance (kb)", fontsize=12)
ax.set_ylabel("Pearson Correlation", fontsize=12)
ax.set_title(f"Distance-Stratified Correlation (Zoom < 500kb) - {CELL_TYPE} Micro-C", fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 500)
plt.tight_layout()
pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_distance_stratified_corr_zoom500kb_{CELL_TYPE}.pdf")
plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
print(f"  Saved: {pdf_path}")
plt.close()


# =====================================================================
# 5b. Distance-stratified SCC plots
# =====================================================================
print(f"\n{'='*60}")
print("5b. Distance-stratified SCC plots")
print(f"{'='*60}")

for suffix, xmax in [("", None), ("_zoom", 2000), ("_zoom500kb", 500)]:
    fig, ax = plt.subplots(figsize=(12, 6))
    for scale_name in SCALE_ORDER:
        if scale_name not in scc_strat:
            continue
        ds = scc_strat[scale_name]
        dists_kb = ds["distances"] / 1000.0
        mask = dists_kb >= PLOT_SKIP * 10
        if xmax is not None:
            mask &= dists_kb <= xmax
        ax.plot(dists_kb[mask], ds["mean_corr"][mask], color=COLORS[scale_name],
                label=SCALE_CONFIGS[scale_name]["label"], linewidth=1.5)
        ax.fill_between(dists_kb[mask],
                        ds["mean_corr"][mask] - ds["sem_corr"][mask],
                        ds["mean_corr"][mask] + ds["sem_corr"][mask],
                        color=COLORS[scale_name], alpha=0.15)
    ax.set_xlabel("Genomic Distance (kb)", fontsize=12)
    ax.set_ylabel("Stratified Correlation (SCC, per-distance)", fontsize=12)
    zoom_txt = "" if xmax is None else f" (Zoom < {xmax}kb)"
    ax.set_title(f"Distance-Stratified SCC{zoom_txt} - {CELL_TYPE} Micro-C", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, xmax)
    if xmax is None:
        ax.set_ylim(0, 1.05)
    plt.tight_layout()
    pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_distance_stratified_scc{suffix}_{CELL_TYPE}.pdf")
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    print(f"  Saved: {pdf_path}")
    plt.close()

# Save distance-stratified SCC data for R
scc_strat_records = []
for scale_name in SCALE_ORDER:
    if scale_name not in scc_strat:
        continue
    ds = scc_strat[scale_name]
    for i in range(len(ds["distances"])):
        scc_strat_records.append({
            "Scale": SCALE_CONFIGS[scale_name]["label"],
            "GenomicDistance_Mb": ds["distances"][i] / 1e6,
            "SCC": ds["mean_corr"][i],
            "SCCLower": ds["mean_corr"][i] - ds["sem_corr"][i],
            "SCCUpper": ds["mean_corr"][i] + ds["sem_corr"][i],
            "N_points": ds["n_points"][i],
        })
df_scc_strat = pd.DataFrame(scc_strat_records)
df_scc_strat.to_csv(os.path.join(RESULTS_DIR, f"multi_scale_distance_stratified_scc_data_{CELL_TYPE}.csv"), index=False)
print(f"  Data saved: multi_scale_distance_stratified_scc_data_{CELL_TYPE}.csv")


# =====================================================================
# 6. Insulation Score Analysis
# =====================================================================
print(f"\n{'='*60}")
print("6. Insulation score Pearson correlation")
print(f"{'='*60}")

for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    targets = results[scale_name]["targets_all"]
    preds = results[scale_name]["preds_all"]
    n = len(targets)

    print(f"\n  {scale_name} ({n} intervals)...")
    ins_pearsons = []

    for i in tqdm(range(n), desc=f"  Insulation ({scale_name})"):
        tgt_exp = np.exp2(targets[i].squeeze())
        pred_exp = np.exp2(preds[i].squeeze())
        ins_tgt = epifold.metrics.insulation_score_from_matrix(tgt_exp, window=10)
        ins_pred = epifold.metrics.insulation_score_from_matrix(pred_exp, window=10)
        mask = ~(np.isnan(ins_tgt) | np.isnan(ins_pred))
        if mask.sum() > 10:
            corr = np.corrcoef(ins_tgt[mask], ins_pred[mask])[0, 1]
            ins_pearsons.append(corr)
        else:
            ins_pearsons.append(np.nan)

    results[scale_name]["ins_pearson_list"] = ins_pearsons
    results[scale_name]["ins_pearson_mean"] = np.nanmean(ins_pearsons)
    results[scale_name]["ins_pearson_median"] = np.nanmedian(ins_pearsons)
    print(f"    Mean Insulation Pearson: {results[scale_name]['ins_pearson_mean']:.4f}")

# Box plot for insulation score Pearson
fig, ax = plt.subplots(figsize=(10, 6))
ins_data = []
for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    label = SCALE_CONFIGS[scale_name]["label"]
    for v in results[scale_name]["ins_pearson_list"]:
        if not np.isnan(v):
            ins_data.append({"Scale": label, "Insulation Pearson": v})

if ins_data:
    df_ins = pd.DataFrame(ins_data)
    palette = [COLORS[s] for s in SCALE_ORDER if s in results]
    sns.boxplot(x="Scale", y="Insulation Pearson", data=df_ins, palette=palette,
                hue="Scale", legend=False)
    plt.title(f"Multi-Scale Insulation Score Pearson ({CELL_TYPE} Micro-C)", fontsize=14)
    plt.ylabel("Pearson Correlation of Insulation Scores")
    plt.xlabel("Scale")
    plt.tight_layout()
    pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_insulation_pearson_boxplot_{CELL_TYPE}.pdf")
    plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
    print(f"  Saved: {pdf_path}")
    plt.close()

    # Save insulation pearson raw data for R
    df_ins.to_csv(os.path.join(RESULTS_DIR, f"multi_scale_insulation_pearson_data_{CELL_TYPE}.csv"), index=False)

# Scale-stratified insulation score Pearson
# ---------------------------------------------------------------------
# Insulation score is a 1D positional track, not a function of distance from
# the diagonal, so the natural "stratification" axis is the diamond-window
# SIZE used to compute it: small windows capture fine/sub-TAD boundaries,
# large windows capture coarse compartment-scale insulation. For each diamond
# window we pool the insulation values of every locus across all intervals and
# compute a single genome-wide Pearson between prediction and target.
print(f"\n{'='*60}")
print("6b. Scale-stratified insulation Pearson (vs diamond-window size)")
print(f"{'='*60}")

INSULATION_SCALES_KB = [30, 50, 100, 250, 500]

def _insulation_pair(mat_log2_t, mat_log2_p, window_bins):
    it = epifold.metrics.insulation_score_from_matrix(np.exp2(mat_log2_t), window=window_bins)
    ip = epifold.metrics.insulation_score_from_matrix(np.exp2(mat_log2_p), window=window_bins)
    return it, ip

ins_scale_strat = {}

for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    targets = results[scale_name]["targets_all"]
    preds = results[scale_name]["preds_all"]
    n = len(targets)
    res_kb = SCALE_CONFIGS[scale_name]["resolution"] // 1000
    window_mb = SCALE_CONFIGS[scale_name]["window_size"] / 1e6

    print(f"\n  {scale_name} ({n} intervals)...")
    scale_kb_list, corr_list, low_list, high_list, n_list = [], [], [], [], []

    for w_kb in INSULATION_SCALES_KB:
        w_bins = max(int(round(w_kb / res_kb)), 1)
        # A w_kb diamond needs ~2*w_kb of context; skip scales too large for the window.
        if 2 * w_bins >= targets[0].shape[0]:
            continue
        pairs = Parallel(n_jobs=N_JOBS)(
            delayed(_insulation_pair)(targets[i].squeeze(), preds[i].squeeze(), w_bins)
            for i in range(n)
        )
        it = np.concatenate([p[0] for p in pairs])
        ip = np.concatenate([p[1] for p in pairs])
        mask = np.isfinite(it) & np.isfinite(ip)
        m = int(mask.sum())
        if m < 10 or it[mask].std() == 0 or ip[mask].std() == 0:
            continue
        r, _ = pearsonr(it[mask], ip[mask])
        z = np.arctanh(np.clip(r, -0.9999, 0.9999))
        se_z = 1.0 / np.sqrt(max(m - 3, 1))
        scale_kb_list.append(w_kb)
        corr_list.append(r)
        low_list.append(np.tanh(z - 1.96 * se_z))
        high_list.append(np.tanh(z + 1.96 * se_z))
        n_list.append(m)
        print(f"    window={w_kb:>4}kb ({w_bins} bins): Pearson={r:.4f}  (n={m})")

    ins_scale_strat[scale_name] = {
        "scale_kb": np.array(scale_kb_list),
        "pearson": np.array(corr_list),
        "pearson_low": np.array(low_list),
        "pearson_high": np.array(high_list),
        "n_points": np.array(n_list),
    }

# Plot: Pearson vs insulation diamond-window size, one line per genomic scale
fig, ax = plt.subplots(figsize=(10, 6))
for scale_name in SCALE_ORDER:
    if scale_name not in ins_scale_strat:
        continue
    d = ins_scale_strat[scale_name]
    if len(d["scale_kb"]) == 0:
        continue
    ax.plot(d["scale_kb"], d["pearson"], marker="o",
            color=COLORS[scale_name], label=SCALE_CONFIGS[scale_name]["label"], linewidth=1.5)
    ax.fill_between(d["scale_kb"], d["pearson_low"], d["pearson_high"],
                    color=COLORS[scale_name], alpha=0.15)
ax.set_xscale("log")
ax.set_xticks(INSULATION_SCALES_KB)
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.set_xlabel("Insulation diamond-window size (kb)", fontsize=12)
ax.set_ylabel("Insulation Score Pearson (genome-wide)", fontsize=12)
ax.set_title(f"Scale-Stratified Insulation Score Pearson ({CELL_TYPE} Micro-C)", fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, which="both")
ax.set_ylim(0, 1.05)
plt.tight_layout()
pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_insulation_scale_stratified_pearson_{CELL_TYPE}.pdf")
plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
print(f"\n  Saved: {pdf_path}")
plt.close()

# Save scale-stratified insulation pearson data for R
ins_scale_records = []
for scale_name in SCALE_ORDER:
    if scale_name not in ins_scale_strat:
        continue
    d = ins_scale_strat[scale_name]
    for i in range(len(d["scale_kb"])):
        ins_scale_records.append({
            "Scale": SCALE_CONFIGS[scale_name]["label"],
            "InsulationWindow_kb": d["scale_kb"][i],
            "Pearson": d["pearson"][i],
            "PearsonLower": d["pearson_low"][i],
            "PearsonUpper": d["pearson_high"][i],
            "N_points": d["n_points"][i],
        })
df_ins_scale = pd.DataFrame(ins_scale_records)
df_ins_scale.to_csv(os.path.join(RESULTS_DIR, f"multi_scale_insulation_scale_stratified_pearson_data_{CELL_TYPE}.csv"), index=False)
print(f"  Data saved: multi_scale_insulation_scale_stratified_pearson_data_{CELL_TYPE}.csv")


# =====================================================================
# 7. Training curves
# =====================================================================
print(f"\n{'='*60}")
print("7. Training curves")
print(f"{'='*60}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
dirs = {
    s: os.path.join(MODEL_BASE, f"epifold_hffc6_{s.lower()}")
    for s in SCALE_ORDER
}

for scale_name in SCALE_ORDER:
    run_dir = dirs[scale_name]
    metrics_csv = os.path.join(run_dir, "lightning_logs", "metrics.csv")
    if not os.path.exists(metrics_csv):
        continue
    df = pd.read_csv(metrics_csv)

    df_train = df[df["train_loss_epoch"].notna()]
    if len(df_train) > 0:
        ax1.plot(df_train["epoch"], df_train["train_loss_epoch"],
                 color=COLORS[scale_name], label=f"{scale_name} train", linewidth=1.5, alpha=0.7)

    # val_loss is logged per-step; aggregate per epoch
    if "val_loss" in df.columns:
        df_val_agg = df[df["val_loss"].notna()].groupby("epoch")["val_loss"].mean()
        if len(df_val_agg) > 0:
            ax1.plot(df_val_agg.index, df_val_agg.values,
                     color=COLORS[scale_name], label=f"{scale_name} val", linestyle="--", linewidth=1.5)

    if "val_pearson" in df.columns:
        df_val_p = df[df["val_pearson"].notna()].groupby("epoch")["val_pearson"].mean()
        if len(df_val_p) > 0:
            ax2.plot(df_val_p.index, df_val_p.values,
                     color=COLORS[scale_name], label=scale_name, linewidth=1.5)

ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss (MSE)")
ax1.set_title(f"Training/Validation Loss - {CELL_TYPE} Multi-Scale")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Pearson Correlation")
ax2.set_title(f"Validation Pearson Correlation - {CELL_TYPE} Multi-Scale")
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_training_curves_{CELL_TYPE}.pdf")
plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
print(f"  Saved: {pdf_path}")
plt.close()


# =====================================================================
# DONE
# =====================================================================
print(f"\n{'='*60}")
print("Analysis complete! Results:")
print(f"{'='*60}")
for f in sorted(os.listdir(RESULTS_DIR)):
    fpath = os.path.join(RESULTS_DIR, f)
    if os.path.isfile(fpath):
        print(f"  {f}  ({os.path.getsize(fpath)/1024:.1f} KB)")
