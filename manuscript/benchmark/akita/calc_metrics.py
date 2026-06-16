"""Compute per-region SCC and PearsonR for Akita, 1M, and 2M ChIP models.

For 2M chip models: predictions are cropped from 1000x1000 to center 448x448
(indices 276:724) to match the Akita/1M resolution. Regions are matched by
genomic coordinates (chr, start, stop) at 1M resolution.

Output: per-model CSVs in results/ with per-region metrics.
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from joblib import Parallel, delayed
import tqdm

PROJECT_ROOT = "/gpfs/projects/p32700/EpiFold"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import epifold.metrics
from cooltools.lib.numutils import set_diag

# --- Load data ---
akita_pred = np.load(os.path.join(SCRIPT_DIR, "results/akita_pred/akita_test_pred.npy"))
akita_target = np.load(os.path.join(SCRIPT_DIR, "results/akita_pred/akita_test_target.npy"))
test_regions = pd.read_csv(os.path.join(SCRIPT_DIR, "results/akita_pred/akita_test_regions.csv"))

# 1M model predictions
epifold_1m_pred = np.load(os.path.join(SCRIPT_DIR, "results/epifold_1m/epifold_akita_test_pred.npy"))

# 2M chip model predictions
chip_models = {}
for name in ["H1ESC", "HFF"]:
    pred_path = os.path.join(SCRIPT_DIR, f"results/epifold_{name}_chip_2m/pred.npy")
    regions_path = os.path.join(SCRIPT_DIR, f"results/epifold_{name}_chip_2m/regions_1m.csv")
    if os.path.exists(pred_path) and os.path.exists(regions_path):
        chip_models[name] = {
            "pred": np.load(pred_path, mmap_mode="r"),
            "regions": pd.read_csv(regions_path),
        }
        print(f"Loaded {name} chip: pred {chip_models[name]['pred'].shape}, "
              f"regions {len(chip_models[name]['regions'])}")

n_regions = len(test_regions)
skip_1m = "--skip-1m" in sys.argv
n_test = n_regions
for a in sys.argv[1:]:
    if a.isdigit():
        n_test = min(int(a), n_regions)
print(f"Akita test regions: {n_regions}, computing metrics for first {n_test}")
print(f"Skip 1M: {skip_1m}")


def from_upper_triu(vector_repr, matrix_len, num_diags):
    z = np.zeros((matrix_len, matrix_len))
    triu_tup = np.triu_indices(matrix_len, num_diags)
    z[triu_tup] = vector_repr
    for i in range(-num_diags + 1, num_diags):
        set_diag(z, np.nan, i)
    return z + z.T


def calc_akita_epi1m(i, sample_id):
    """Compute metrics for Akita and 1M EpiFold model on region i, cell type sample_id."""
    akita_target_mat = from_upper_triu(akita_target[i][:, sample_id], matrix_len=448, num_diags=2)
    akita_pred_mat = from_upper_triu(akita_pred[i][:, sample_id], matrix_len=448, num_diags=2)
    epi_mat = epifold_1m_pred[i, sample_id].copy()

    for d in range(-2, 3):
        set_diag(akita_target_mat, np.nan, d)
        set_diag(akita_pred_mat, np.nan, d)
        set_diag(epi_mat, np.nan, d)

    target_flat = np.nan_to_num(akita_target_mat.flatten())
    akita_flat = np.nan_to_num(akita_pred_mat.flatten())
    epi_flat = np.nan_to_num(epi_mat.flatten())

    a_pr = pearsonr(target_flat, akita_flat)[0]
    e_pr = pearsonr(target_flat, epi_flat)[0]
    a_scc = epifold.metrics.calculate_scc(
        np.exp(np.nan_to_num(akita_pred_mat)), np.exp(np.nan_to_num(akita_target_mat)),
        normalize=False, h=5)
    e_scc = epifold.metrics.calculate_scc(
        np.exp(np.nan_to_num(epi_mat)), np.exp(np.nan_to_num(akita_target_mat)),
        normalize=False, h=5)
    return a_pr, e_pr, a_scc, e_scc


def calc_chip_model(chip_pred_2m, local_idx, akita_idx, sample_id):
    """Compute metrics for a 2M chip model.
    
    chip_pred_2m: (N, 1, 1000, 1000) array (mmap)
    local_idx: index into chip_pred_2m for this region
    akita_idx: index into akita arrays for this region
    sample_id: 0=HFF, 1=H1ESC (which akita channel to compare against)
    """
    # Crop 2M (1000x1000) -> center 448x448
    ep_mat = chip_pred_2m[local_idx, 0, 276:724, 276:724].copy()

    akita_target_mat = from_upper_triu(akita_target[akita_idx][:, sample_id], matrix_len=448, num_diags=2)
    akita_pred_mat = from_upper_triu(akita_pred[akita_idx][:, sample_id], matrix_len=448, num_diags=2)

    for d in range(-2, 3):
        set_diag(akita_target_mat, np.nan, d)
        set_diag(akita_pred_mat, np.nan, d)
        set_diag(ep_mat, np.nan, d)

    target_flat = np.nan_to_num(akita_target_mat.flatten())
    e_flat = np.nan_to_num(ep_mat.flatten())

    e_pr = pearsonr(target_flat, e_flat)[0]
    e_scc = epifold.metrics.calculate_scc(
        np.exp(np.nan_to_num(ep_mat)), np.exp(np.nan_to_num(akita_target_mat)),
        normalize=False, h=5)
    return e_pr, e_scc


def match_regions(chip_regions_1m):
    """Match chip model 1M regions to akita test set indices.
    
    Returns array of akita indices (same length as chip_regions_1m).
    -1 for unmatched regions.
    """
    matched = []
    for _, row in chip_regions_1m.iterrows():
        mask = (test_regions["chr"] == row["chr"]) & \
               (test_regions["start"] == row["start"]) & \
               (test_regions["stop"] == row["stop"])
        idx = test_regions[mask].index.tolist()
        matched.append(idx[0] if idx else -1)
    return np.array(matched)


# ============================================================
# 1. Compute Akita + 1M model metrics (parallel by region)
# ============================================================
if not skip_1m:
    for sample_id, sample_name in [(0, "HFF"), (1, "H1ESC")]:
        print(f"\n{'='*50}")
        print(f"Computing Akita + 1M metrics for {sample_name} ({n_test} regions)...")

        results = Parallel(n_jobs=20, backend="loky")(
            delayed(calc_akita_epi1m)(i, sample_id) for i in tqdm.tqdm(range(n_test))
        )
        a_prs, e_prs, a_sccs, e_sccs = map(list, zip(*results))

        res_df = test_regions.head(n_test).copy()
        res_df["akita_pearsonr"] = a_prs
        res_df["epifold_1m_pearsonr"] = e_prs
        res_df["akita_scc"] = a_sccs
        res_df["epifold_1m_scc"] = e_sccs

        out_path = os.path.join(SCRIPT_DIR, f"results/epifold_1m/{sample_name}_vs_akita.csv")
        res_df.to_csv(out_path, index=False)
        print(f"  Akita:     PearsonR={np.mean(a_prs):.4f}, SCC={np.mean(a_sccs):.4f}")
        print(f"  EpiFold 1M: PearsonR={np.mean(e_prs):.4f}, SCC={np.mean(e_sccs):.4f}")
        print(f"  Saved: {out_path}")
else:
    print("\nSkipping 1M computation (--skip-1m)")


# ============================================================
# 2. Compute 2M chip model metrics (crop to 448x448)
# ============================================================
HALF_EXPAND = (2_048_000 - 1_048_576) // 2  # 524288
CHROM_SIZES = {"chr11": 135_086_622, "chr12": 133_275_309}

for chip_name, chip_data in chip_models.items():
    chip_pred = chip_data["pred"]
    chip_regions = chip_data["regions"]
    n_chip = len(chip_regions)

    # Match chip 1M regions to akita test set
    akita_indices = match_regions(chip_regions)
    valid = akita_indices >= 0
    print(f"\n{'='*50}")
    print(f"{chip_name} chip: matched {valid.sum()}/{n_chip} regions to Akita test set")

    if valid.sum() == 0:
        print("  No matches, skipping.")
        continue

    # Akita channel: 0=HFF, 1=H1ESC (chip model corresponds to its own cell type)
    if chip_name == "HFF":
        sample_id = 0
    elif chip_name == "H1ESC":
        sample_id = 1
    else:
        sample_id = 0

    # Compute chip model metrics
    chip_prs, chip_sccs = [], []
    for local_i in tqdm.tqdm(range(n_chip)):
        akita_i = akita_indices[local_i]
        if akita_i < 0:
            continue
        e_pr, e_scc = calc_chip_model(chip_pred, local_i, akita_i, sample_id)
        chip_prs.append(e_pr)
        chip_sccs.append(e_scc)

    # Also get Akita metrics for the matched subset
    matched_akita_indices = akita_indices[valid]
    a_prs_sub = [pearsonr(
        np.nan_to_num(from_upper_triu(akita_target[i][:, sample_id], 448, 2).flatten()),
        np.nan_to_num(from_upper_triu(akita_pred[i][:, sample_id], 448, 2).flatten())
    )[0] for i in matched_akita_indices]

    a_sccs_sub = []
    for i in matched_akita_indices:
        tgt_mat = from_upper_triu(akita_target[i][:, sample_id], 448, 2)
        pred_mat = from_upper_triu(akita_pred[i][:, sample_id], 448, 2)
        for d in range(-2, 3):
            set_diag(tgt_mat, np.nan, d)
            set_diag(pred_mat, np.nan, d)
        a_sccs_sub.append(epifold.metrics.calculate_scc(
            np.exp(np.nan_to_num(pred_mat)), np.exp(np.nan_to_num(tgt_mat)),
            normalize=False, h=5))

    print(f"\n  Summary on matched {len(chip_prs)} regions (cropped 448x448):")
    print(f"  Akita:        PearsonR={np.mean(a_prs_sub):.4f}, SCC={np.mean(a_sccs_sub):.4f}")
    print(f"  {chip_name} chip (crop): PearsonR={np.mean(chip_prs):.4f}, SCC={np.mean(chip_sccs):.4f}")

    # Save cropped vs Akita
    chip_regions_valid = chip_regions[valid].copy()
    chip_regions_valid["akita_pearsonr"] = a_prs_sub
    chip_regions_valid[f"{chip_name}_chip_pearsonr"] = chip_prs
    chip_regions_valid["akita_scc"] = a_sccs_sub
    chip_regions_valid[f"{chip_name}_chip_scc"] = chip_sccs
    out_path = os.path.join(SCRIPT_DIR, f"results/epifold_{chip_name}_chip_2m/vs_akita.csv")
    chip_regions_valid.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}")

    # ==========================================================
    # 3. Full 2M metrics (pred vs target, 1000x1000) — parallel
    # ==========================================================
    target_path = os.path.join(SCRIPT_DIR, f"results/epifold_{chip_name}_chip_2m/target.npy")
    if os.path.exists(target_path):
        chip_target = np.load(target_path, mmap_mode="r")

        def calc_full_2m(local_i):
            p = chip_pred[local_i, 0].copy()
            t = chip_target[local_i, 0].copy()
            pr = pearsonr(p.flatten(), t.flatten())[0]
            scc = epifold.metrics.calculate_scc(
                np.exp(p), np.exp(t), normalize=False, h=5)
            return pr, scc

        n_chip_valid = len(chip_prs)
        results = Parallel(n_jobs=20, backend="loky")(
            delayed(calc_full_2m)(i) for i in tqdm.tqdm(range(n_chip_valid), desc=f"  {chip_name} full 2M")
        )
        self_prs, self_sccs = map(list, zip(*results))

        chip_regions_valid_out = chip_regions[valid].copy()
        chip_regions_valid_out[f"{chip_name}_chip_pearsonr"] = self_prs
        chip_regions_valid_out[f"{chip_name}_chip_scc"] = self_sccs

        self_out = os.path.join(SCRIPT_DIR, f"results/epifold_{chip_name}_chip_2m/metrics.csv")
        chip_regions_valid_out.to_csv(self_out, index=False)
        print(f"  {chip_name} full 2M: PearsonR={np.mean(self_prs):.4f}, SCC={np.mean(self_sccs):.4f}")
        print(f"  Saved: {self_out}")
    else:
        print(f"  No target.npy found for {chip_name}, skipping full 2M metrics")

print("\nAll metrics computed.")
