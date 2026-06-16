"""Compute per-region SCC and PearsonR for EpiFold 4M and Orca 1M models.

Aligns Orca and EpiFold samples by genomic coordinates (chrom, start, end).
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from joblib import Parallel, delayed
import tqdm

PROJECT_ROOT = "/gpfs/projects/p32700/EpiFold"
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import epifold.metrics

# --- Config ---
N_JOBS = 20
H_SCC = 5

# --- Load data ---
epifold_dir = "results/epifold_pred"
orca_dir = "results/orca_pred"

print("Loading EpiFold 4M predictions...")
epifold_hff_pred = np.load(os.path.join(epifold_dir, "epifold_4m_hff_pred.npy"), mmap_mode="r")
epifold_h1esc_pred = np.load(os.path.join(epifold_dir, "epifold_4m_h1esc_pred.npy"), mmap_mode="r")
epifold_hff_target = np.load(os.path.join(epifold_dir, "epifold_4m_hff_target.npy"), mmap_mode="r")
epifold_h1esc_target = np.load(os.path.join(epifold_dir, "epifold_4m_h1esc_target.npy"), mmap_mode="r")

print("Loading Orca predictions...")
orca_hff_pred = np.load(os.path.join(orca_dir, "orca_hff_pred.npy"), mmap_mode="r")
orca_h1esc_pred = np.load(os.path.join(orca_dir, "orca_h1esc_pred.npy"), mmap_mode="r")
orca_hff_target = np.load(os.path.join(orca_dir, "orca_hff_targets.npy"), mmap_mode="r")
orca_h1esc_target = np.load(os.path.join(orca_dir, "orca_h1esc_targets.npy"), mmap_mode="r")

# Load intervals
intervals_4m = pd.read_csv(os.path.join(epifold_dir, "intervals_4m.csv"))
intervals_1m = pd.read_csv(os.path.join(epifold_dir, "intervals_1m.csv"))
orca_intervals = pd.read_csv(os.path.join(orca_dir, "orca_test_intervals.csv"))

# Create mapping from EpiFold 1M intervals to Orca indices
# Match by (chrom, start, end)
print("Aligning Orca and EpiFold samples by genomic coordinates...")
orca_indices = []
matched_count = 0
for _, row in intervals_1m.iterrows():
    mask = ((orca_intervals["chrom"] == row["chrom"]) & 
            (orca_intervals["start"] == row["start"]) & 
            (orca_intervals["end"] == row["end"]))
    orca_match = orca_intervals[mask]
    if len(orca_match) > 0:
        orca_indices.append(orca_match.index[0])
        matched_count += 1
    else:
        orca_indices.append(-1)  # No match

orca_indices = np.array(orca_indices)
valid_mask = orca_indices >= 0
print(f"Matched {matched_count}/{len(intervals_1m)} EpiFold samples to Orca")

# Filter to only matched samples
epifold_hff_pred = epifold_hff_pred[valid_mask]
epifold_h1esc_pred = epifold_h1esc_pred[valid_mask]
epifold_hff_target = epifold_hff_target[valid_mask]
epifold_h1esc_target = epifold_h1esc_target[valid_mask]
intervals_4m = intervals_4m[valid_mask].reset_index(drop=True)
intervals_1m = intervals_1m[valid_mask].reset_index(drop=True)
orca_indices = orca_indices[valid_mask]
n_samples = len(intervals_1m)
print(f"Valid samples: {n_samples}")


def calc_epifold_4m(i, cell):
    """Compute metrics for EpiFold 4M (1000x1000) vs 4M target."""
    if cell == "HFF":
        pred = epifold_hff_pred[i, 0].copy()
        target = epifold_hff_target[i].copy()
    else:
        pred = epifold_h1esc_pred[i, 0].copy()
        target = epifold_h1esc_target[i].copy()
    
    pr = pearsonr(pred.flatten(), target.flatten())[0]
    scc = epifold.metrics.calculate_scc(pred, target, normalize=False, h=H_SCC)
    return pr, scc


def calc_epifold_cropped(i, cell):
    """Compute metrics for EpiFold 4M cropped to center 250x250 vs 1M target."""
    if cell == "HFF":
        pred = epifold_hff_pred[i, 0, 375:625, 375:625].copy()
        target = epifold_hff_target[i, 375:625, 375:625].copy()
    else:
        pred = epifold_h1esc_pred[i, 0, 375:625, 375:625].copy()
        target = epifold_h1esc_target[i, 375:625, 375:625].copy()
    
    pr = pearsonr(pred.flatten(), target.flatten())[0]
    scc = epifold.metrics.calculate_scc(pred, target, normalize=False, h=H_SCC)
    return pr, scc


def calc_orca(i, cell):
    """Compute metrics for Orca 1M vs 1M target."""
    idx = orca_indices[i]
    if cell == "HFF":
        pred = orca_hff_pred[idx].copy()
        target = orca_hff_target[idx].copy()
    else:
        pred = orca_h1esc_pred[idx].copy()
        target = orca_h1esc_target[idx].copy()
    
    pr = pearsonr(pred.flatten(), target.flatten())[0]
    scc = epifold.metrics.calculate_scc(pred, target, normalize=False, h=H_SCC)
    return pr, scc


# ============================================================
# Compute metrics for each cell type
# ============================================================
for cell in ["HFF", "H1ESC"]:
    print(f"\n{'='*50}")
    print(f"Computing metrics for {cell} ({n_samples} samples)...")
    
    # EpiFold 4M full (1000x1000)
    print(f"  EpiFold 4M full (1000x1000)...")
    epi4m_results = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(calc_epifold_4m)(i, cell) for i in tqdm.tqdm(range(n_samples))
    )
    epi4m_prs, epi4m_sccs = map(list, zip(*epi4m_results))
    
    # EpiFold 4M cropped (250x250)
    print(f"  EpiFold 4M cropped (250x250)...")
    epicrop_results = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(calc_epifold_cropped)(i, cell) for i in tqdm.tqdm(range(n_samples))
    )
    epicrop_prs, epicrop_sccs = map(list, zip(*epicrop_results))
    
    # Orca 1M (250x250)
    print(f"  Orca 1M (250x250)...")
    orca_results = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(calc_orca)(i, cell) for i in tqdm.tqdm(range(n_samples))
    )
    orca_prs, orca_sccs = map(list, zip(*orca_results))
    
    # Build results DataFrame
    res_df = intervals_4m.copy()
    res_df["epifold_4m_full_pearsonr"] = epi4m_prs
    res_df["epifold_4m_full_scc"] = epi4m_sccs
    res_df["epifold_4m_cropped_pearsonr"] = epicrop_prs
    res_df["epifold_4m_cropped_scc"] = epicrop_sccs
    res_df["orca_1m_pearsonr"] = orca_prs
    res_df["orca_1m_scc"] = orca_sccs
    
    # Save
    out_path = os.path.join(epifold_dir, f"metrics_{cell}.csv")
    res_df.to_csv(out_path, index=False)
    
    # Print summary
    print(f"\n  === {cell} Summary ===")
    print(f"  EpiFold 4M full:    PearsonR={np.mean(epi4m_prs):.4f}, SCC={np.mean(epi4m_sccs):.4f}")
    print(f"  EpiFold 4M cropped: PearsonR={np.mean(epicrop_prs):.4f}, SCC={np.mean(epicrop_sccs):.4f}")
    print(f"  Orca 1M:            PearsonR={np.mean(orca_prs):.4f}, SCC={np.mean(orca_sccs):.4f}")
    print(f"  Saved: {out_path}")

print("\nAll metrics computed.")
