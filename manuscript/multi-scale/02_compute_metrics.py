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
TMP_BASE = os.path.join(PROJ_DIR, "tmp", "multi-scale")
PRED_DIR = os.path.join(SCRIPT_DIR, "results", "predictions")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

SCALE_CONFIGS = {
    "2M":  {"window_size": 2000000,  "resolution": 10000, "label": "2Mb (10kb)"},
    "4M":  {"window_size": 4000000,  "resolution": 10000, "label": "4Mb (10kb)"},
    "8M":  {"window_size": 8000000,  "resolution": 10000, "label": "8Mb (10kb)"},
    "10M": {"window_size": 10000000, "resolution": 10000, "label": "10Mb (10kb)"},
}

SCC_H = 20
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

def _compute_dist_strat_corrs(target, pred, max_dist):
    scores = []
    for d in range(max_dist):
        if len(pred) - d < 2:
            break
        diag_p = np.diagonal(pred, offset=d)
        diag_t = np.diagonal(target, offset=d)
        mask = ~(np.isnan(diag_p) | np.isnan(diag_t))
        if mask.sum() < 2:
            scores.append(np.nan)
        else:
            r, _ = pearsonr(diag_p[mask], diag_t[mask])
            scores.append(r)
    return np.array(scores)

for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    targets = results[scale_name]["targets_all"]
    preds = results[scale_name]["preds_all"]
    n = len(targets)
    n_bins = targets[0].shape[0]
    max_dist = n_bins - 1

    print(f"\n  {scale_name} ({n} intervals, {n_bins}x{n_bins}, max_dist={max_dist})...")

    all_corrs = []
    for i in tqdm(range(n), desc=f"  DistStrat ({scale_name})"):
        corrs = _compute_dist_strat_corrs(targets[i].squeeze(), preds[i].squeeze(), max_dist)
        all_corrs.append(corrs)

    max_len = max(len(c) for c in all_corrs)
    padded = np.full((len(all_corrs), max_len), np.nan)
    for i, c in enumerate(all_corrs):
        padded[i, :len(c)] = c

    mean_corrs = np.nanmean(padded, axis=0)
    std_corrs = np.nanstd(padded, axis=0)
    n_valid = np.sum(~np.isnan(padded), axis=0)
    sem_corrs = std_corrs / np.sqrt(np.maximum(n_valid, 1))

    dist_indices = np.arange(max_len)
    genomic_dists = dist_indices * SCALE_CONFIGS[scale_name]["resolution"]

    def rolling_mean(arr, window=10):
        if len(arr) < window:
            return arr
        kernel = np.ones(window) / window
        return np.convolve(arr, kernel, mode="same")

    mean_corrs_smooth = rolling_mean(mean_corrs, window=10)
    sem_corrs_smooth = rolling_mean(np.nan_to_num(sem_corrs), window=10)

    valid_frac = n_valid / len(all_corrs)
    good_mask = valid_frac >= 0.1

    dist_strat[scale_name] = {
        "distances": genomic_dists[good_mask],
        "mean_corr": mean_corrs_smooth[good_mask],
        "sem_corr": sem_corrs_smooth[good_mask],
    }
    print(f"    Max dist: {genomic_dists[good_mask][-1]/1e6:.1f}Mb, Corr@100kb: {mean_corrs_smooth[10]:.4f}")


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

# Distance-stratified insulation score Pearson
# For each position along the insulation profile, compute Pearson between pred and target
# across all intervals
ins_strat = {}

for scale_name in SCALE_ORDER:
    if scale_name not in results:
        continue
    targets = results[scale_name]["targets_all"]
    preds = results[scale_name]["preds_all"]
    n = len(targets)
    n_bins = targets[0].shape[0]

    ins_tgts = []
    ins_preds = []
    for i in range(n):
        tgt_exp = np.exp2(targets[i].squeeze())
        pred_exp = np.exp2(preds[i].squeeze())
        ins_tgts.append(epifold.metrics.insulation_score_from_matrix(tgt_exp, window=10))
        ins_preds.append(epifold.metrics.insulation_score_from_matrix(pred_exp, window=10))
    ins_tgts = np.array(ins_tgts)
    ins_preds = np.array(ins_preds)

    pos_pearsons = []
    pos_n = []  # sample size for CI computation
    for j in range(n_bins):
        col_tgt = ins_tgts[:, j]
        col_pred = ins_preds[:, j]
        mask = ~(np.isnan(col_tgt) | np.isnan(col_pred))
        n_valid = mask.sum()
        if n_valid >= 10:
            corr = np.corrcoef(col_tgt[mask], col_pred[mask])[0, 1]
            pos_pearsons.append(corr)
            pos_n.append(n_valid)
        else:
            pos_pearsons.append(np.nan)
            pos_n.append(0)
    pos_pearsons = np.array(pos_pearsons)
    pos_n = np.array(pos_n)
    genomic_pos = np.arange(n_bins) * SCALE_CONFIGS[scale_name]["resolution"] / 1e6

    # Fisher's z 95% confidence interval
    with np.errstate(invalid="ignore"):
        z = np.arctanh(np.clip(pos_pearsons, -0.9999, 0.9999))
        se_z = 1.0 / np.sqrt(np.maximum(pos_n - 3, 1))
        pos_pearsons_low = np.tanh(z - 1.96 * se_z)
        pos_pearsons_high = np.tanh(z + 1.96 * se_z)
        pos_pearsons_low[~np.isfinite(pos_pearsons_low)] = np.nan
        pos_pearsons_high[~np.isfinite(pos_pearsons_high)] = np.nan

    ins_strat[scale_name] = {
        "genomic_pos": genomic_pos,
        "pos_pearsons": pos_pearsons,
        "pos_pearsons_low": pos_pearsons_low,
        "pos_pearsons_high": pos_pearsons_high,
    }

# Apply rolling-mean smoothing (edge-padded to avoid boundary artifacts)
def _smooth_ins_series(arr, valid):
    if not valid.any():
        return arr
    first, last = np.where(valid)[0][[0, -1]]
    interior = arr[first:last+1]
    half = 5
    padded = np.concatenate([
        np.full(half, interior[0]),
        interior,
        np.full(half, interior[-1]),
    ])
    kernel = np.ones(10) / 10
    smoothed_interior = np.convolve(padded, kernel, mode="valid")[:len(interior)]
    out = arr.copy()
    out[first:last+1] = smoothed_interior
    return out

for scale_name in ins_strat:
    arr = ins_strat[scale_name]["pos_pearsons"].copy()
    valid = ~np.isnan(arr)
    ins_strat[scale_name]["pos_pearsons_smooth"] = _smooth_ins_series(arr, valid)
    ins_strat[scale_name]["pos_pearsons_low_smooth"] = _smooth_ins_series(ins_strat[scale_name]["pos_pearsons_low"].copy(), valid)
    ins_strat[scale_name]["pos_pearsons_high_smooth"] = _smooth_ins_series(ins_strat[scale_name]["pos_pearsons_high"].copy(), valid)

# Full plot
fig, ax = plt.subplots(figsize=(12, 6))
for scale_name in SCALE_ORDER:
    if scale_name not in ins_strat:
        continue
    d = ins_strat[scale_name]
    ax.plot(d["genomic_pos"], d["pos_pearsons_smooth"],
            color=COLORS[scale_name], label=SCALE_CONFIGS[scale_name]["label"], linewidth=1.5)
    ax.fill_between(d["genomic_pos"],
                    d["pos_pearsons_low_smooth"], d["pos_pearsons_high_smooth"],
                    color=COLORS[scale_name], alpha=0.12)

ax.set_xlabel("Genomic Position (Mb)", fontsize=12)
ax.set_ylabel("Insulation Score Pearson", fontsize=12)
ax.set_title(f"Distance-Stratified Insulation Score Pearson ({CELL_TYPE} Micro-C)", fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1.05)
plt.tight_layout()
pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_insulation_stratified_pearson_{CELL_TYPE}.pdf")
plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
print(f"  Saved: {pdf_path}")
plt.close()

# Zoomed version (same data, x-axis limited to 2Mb)
fig, ax = plt.subplots(figsize=(12, 6))
for scale_name in SCALE_ORDER:
    if scale_name not in ins_strat:
        continue
    d = ins_strat[scale_name]
    pos = d["genomic_pos"]
    pear = d["pos_pearsons_smooth"]
    low = d["pos_pearsons_low_smooth"]
    high = d["pos_pearsons_high_smooth"]
    mask = pos <= 2.0
    ax.plot(pos[mask], pear[mask],
            color=COLORS[scale_name], label=SCALE_CONFIGS[scale_name]["label"], linewidth=1.5)
    ax.fill_between(pos[mask], low[mask], high[mask],
                    color=COLORS[scale_name], alpha=0.12)

ax.set_xlabel("Genomic Position (Mb)", fontsize=12)
ax.set_ylabel("Insulation Score Pearson", fontsize=12)
ax.set_title(f"Distance-Stratified Insulation Score Pearson (Zoom < 2Mb) - {CELL_TYPE} Micro-C", fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 2.0)
ax.set_ylim(0, 1.05)
plt.tight_layout()
pdf_path = os.path.join(RESULTS_DIR, f"multi_scale_insulation_stratified_pearson_zoom_{CELL_TYPE}.pdf")
plt.savefig(pdf_path, format="pdf", bbox_inches="tight")
print(f"  Saved: {pdf_path}")
plt.close()

# Save insulation stratified pearson data for R
ins_strat_records = []
for scale_name in SCALE_ORDER:
    if scale_name not in ins_strat:
        continue
    d = ins_strat[scale_name]
    for i in range(len(d["genomic_pos"])):
        ins_strat_records.append({
            "Scale": SCALE_CONFIGS[scale_name]["label"],
            "GenomicPosition_Mb": d["genomic_pos"][i],
            "Pearson": d["pos_pearsons_smooth"][i],
            "PearsonLower": d["pos_pearsons_low_smooth"][i],
            "PearsonUpper": d["pos_pearsons_high_smooth"][i],
        })
df_ins_strat = pd.DataFrame(ins_strat_records)
df_ins_strat.to_csv(os.path.join(RESULTS_DIR, f"multi_scale_insulation_stratified_pearson_data_{CELL_TYPE}.csv"), index=False)
print(f"  Data saved: multi_scale_insulation_stratified_pearson_data_{CELL_TYPE}.csv")


# =====================================================================
# 7. Training curves
# =====================================================================
print(f"\n{'='*60}")
print("7. Training curves")
print(f"{'='*60}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
dirs = {s: os.path.join(TMP_BASE, f"HFFc6_{s}") for s in SCALE_ORDER}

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
