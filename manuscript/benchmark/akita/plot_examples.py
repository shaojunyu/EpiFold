"""Plot example predictions comparing EpiFold 2M chip vs Akita, both cell lines.

Layout: 2 rows (HFF, H1ESC) x 5 columns:
  EpiFold 2M pred | Target 2M | Target crop (448) | EpiFold crop (448) | Akita (448)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(SCRIPT_DIR), "../../src"))
from cooltools.lib.numutils import set_diag

OUT_DIR = os.path.join(SCRIPT_DIR, "results/plots")
os.makedirs(OUT_DIR, exist_ok=True)


def from_upper_triu(vector_repr, matrix_len, num_diags):
    z = np.zeros((matrix_len, matrix_len))
    triu_tup = np.triu_indices(matrix_len, num_diags)
    z[triu_tup] = vector_repr
    for i in range(-num_diags + 1, num_diags):
        set_diag(z, np.nan, i)
    return z + z.T


def load_data():
    data = {}
    akita_regions = pd.read_csv(os.path.join(SCRIPT_DIR, "results/akita_pred/akita_test_regions.csv"))
    akita_pred_all = np.load(os.path.join(SCRIPT_DIR, "results/akita_pred/akita_test_pred.npy"), mmap_mode="r")
    akita_target_all = np.load(os.path.join(SCRIPT_DIR, "results/akita_pred/akita_test_target.npy"), mmap_mode="r")

    for model in ["HFF", "H1ESC"]:
        pred_2m = np.load(os.path.join(SCRIPT_DIR, f"results/epifold_{model}_chip_2m/pred.npy"), mmap_mode="r")
        target_2m = np.load(os.path.join(SCRIPT_DIR, f"results/epifold_{model}_chip_2m/target.npy"), mmap_mode="r")
        vs_akita = pd.read_csv(os.path.join(SCRIPT_DIR, f"results/epifold_{model}_chip_2m/vs_akita.csv"))
        metrics = pd.read_csv(os.path.join(SCRIPT_DIR, f"results/epifold_{model}_chip_2m/metrics.csv"))

        matched_idx = []
        for _, row in vs_akita.iterrows():
            mask = (akita_regions["chr"] == row["chr"]) & \
                   (akita_regions["start"] == row["start"]) & \
                   (akita_regions["stop"] == row["stop"])
            idx = akita_regions[mask].index.tolist()
            matched_idx.append(idx[0] if idx else -1)
        matched_idx = np.array(matched_idx)
        valid = matched_idx >= 0

        sample_id = 0 if model == "HFF" else 1
        data[model] = {
            "pred_2m": pred_2m,
            "target_2m": target_2m,
            "vs_akita": vs_akita,
            "metrics": metrics,
            "akita_idx": matched_idx,
            "akita_pred": akita_pred_all[matched_idx[valid]][:, :, sample_id],
            "akita_target": akita_target_all[matched_idx[valid]][:, :, sample_id],
        }
    return data


def plot_row(axes, model_name, pred_2m, target_2m, akita_pred_sub, akita_target_sub, idx,
             pr_full, scc_full, pr_crop, scc_crop, pr_akita, scc_akita):
    ep_full = pred_2m[idx, 0]
    tgt_full = target_2m[idx, 0]
    ep_crop = ep_full[276:724, 276:724]
    tgt_crop = tgt_full[276:724, 276:724]
    akita_pred_mat = from_upper_triu(akita_pred_sub[idx], matrix_len=448, num_diags=2)
    akita_tgt_mat = from_upper_triu(akita_target_sub[idx], matrix_len=448, num_diags=2)

    matrices = [ep_full, tgt_full, tgt_crop, ep_crop, akita_pred_mat]
    titles = [
        f"EpiFold 2M pred\nPR={pr_full:.3f} SCC={scc_full:.3f}",
        "Target 2M",
        "Target crop (448)",
        f"EpiFold crop (448)\nPR={pr_crop:.3f} SCC={scc_crop:.3f}",
        f"Akita\nPR={pr_akita:.3f} SCC={scc_akita:.3f}",
    ]
    vmins = [-2, -2, -2, -2, -2]
    vmaxs = [2, 2, 2, 2, 2]

    for j, (ax, mat, title, vmin, vmax) in enumerate(zip(axes, matrices, titles, vmins, vmaxs)):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_title(title, fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        # Dashed rectangle on Target 2M to show crop region
        if j == 1:
            rect = plt.Rectangle((276, 276), 448, 448, linewidth=1, edgecolor='black', 
                                 facecolor='none', linestyle='--')
            ax.add_patch(rect)
    return im


def main():
    print(f"Loading data...")
    data = load_data()

    # Get common regions (same 1M coordinates for both models)
    hff_regions = data["HFF"]["vs_akita"][["chr", "start", "stop"]]
    h1esc_regions = data["H1ESC"]["vs_akita"][["chr", "start", "stop"]]

    # Use the ordering from HFF, find matching H1ESC indices
    common = []
    for i, (_, r) in enumerate(hff_regions.iterrows()):
        mask = (h1esc_regions["chr"] == r["chr"]) & \
               (h1esc_regions["start"] == r["start"]) & \
               (h1esc_regions["stop"] == r["stop"])
        j = h1esc_regions[mask].index.tolist()
        if j:
            common.append((i, j[0]))
    print(f"Common regions: {len(common)}")

    # Use specified indices from command line, or auto-select worst akita regions
    if len(sys.argv) > 2:
        picks = [int(x) for x in sys.argv[2:]]
        print(f"Using specified indices: {picks}")
    else:
        # Sort by akita_pearsonr (ascending = worst first)
        akita_pr_avg = np.array([
            (data["HFF"]["vs_akita"].iloc[i]["akita_pearsonr"] +
             data["H1ESC"]["vs_akita"].iloc[j]["akita_pearsonr"]) / 2
            for i, j in common
        ])
        sorted_idx = np.argsort(akita_pr_avg)
        n = len(common)
        n_examples = int(sys.argv[1]) if len(sys.argv) > 1 else 8
        picks = []
        picks.extend(sorted_idx[:n_examples])
        if n_examples > 0 and len(sorted_idx) > n_examples:
            picks.extend(sorted_idx[-2:])
        picks = list(set(picks))
        picks.sort()
        print(f"Auto-selected {len(picks)} regions (worst akita + best)")

    for rank, pick_ci in enumerate(picks):
        hff_i, h1esc_i = common[pick_ci]
        hff_row = data["HFF"]["vs_akita"].iloc[hff_i]
        h1esc_row = data["H1ESC"]["vs_akita"].iloc[h1esc_i]
        chr_s, start_s, stop_s = hff_row["chr"], int(hff_row["start"]), int(hff_row["stop"])

        fig, axes = plt.subplots(2, 5, figsize=(20, 8))

        # HFF row
        hff_pr_crop = hff_row["HFF_chip_pearsonr"]
        hff_scc_crop = hff_row["HFF_chip_scc"]
        hff_pr_akita = hff_row["akita_pearsonr"]
        hff_scc_akita = hff_row["akita_scc"]
        hff_pr_full = data["HFF"]["metrics"].iloc[hff_i]["HFF_chip_pearsonr"]
        hff_scc_full = data["HFF"]["metrics"].iloc[hff_i]["HFF_chip_scc"]
        plot_row(axes[0], "HFF",
                 data["HFF"]["pred_2m"], data["HFF"]["target_2m"],
                 data["HFF"]["akita_pred"], data["HFF"]["akita_target"], hff_i,
                 hff_pr_full, hff_scc_full, hff_pr_crop, hff_scc_crop, hff_pr_akita, hff_scc_akita)
        axes[0, 0].set_ylabel("HFF", fontsize=10, rotation=0, labelpad=35, va="center")

        # H1ESC row
        h1esc_pr_crop = h1esc_row["H1ESC_chip_pearsonr"]
        h1esc_scc_crop = h1esc_row["H1ESC_chip_scc"]
        h1esc_pr_akita = h1esc_row["akita_pearsonr"]
        h1esc_scc_akita = h1esc_row["akita_scc"]
        h1esc_pr_full = data["H1ESC"]["metrics"].iloc[h1esc_i]["H1ESC_chip_pearsonr"]
        h1esc_scc_full = data["H1ESC"]["metrics"].iloc[h1esc_i]["H1ESC_chip_scc"]
        im = plot_row(axes[1], "H1ESC",
                 data["H1ESC"]["pred_2m"], data["H1ESC"]["target_2m"],
                 data["H1ESC"]["akita_pred"], data["H1ESC"]["akita_target"], h1esc_i,
                 h1esc_pr_full, h1esc_scc_full, h1esc_pr_crop, h1esc_scc_crop, h1esc_pr_akita, h1esc_scc_akita)
        axes[1, 0].set_ylabel("H1ESC", fontsize=10, rotation=0, labelpad=35, va="center")

        # Shared colorbar
        cbar = fig.colorbar(im, ax=axes, orientation="vertical", fraction=0.02, pad=0.02)
        cbar.set_label("Contact probability (log)", fontsize=8)

        suptitle = (f"Region: {chr_s}:{start_s}-{stop_s}  |  "
                    f"HFF crop PR={hff_pr_crop:.3f} SCC={hff_scc_crop:.3f}  "
                    f"H1ESC crop PR={h1esc_pr_crop:.3f} SCC={h1esc_scc_crop:.3f}")
        fig.suptitle(suptitle, fontsize=10, fontweight="bold")

        out_path = os.path.join(OUT_DIR, f"example_{chr_s}_{start_s}_{stop_s}_HFF{hff_pr_crop:.3f}_H1ESC{h1esc_pr_crop:.3f}.pdf")
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"  [{rank+1}/{len(picks)}] {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
