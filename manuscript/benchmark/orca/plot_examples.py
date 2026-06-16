"""Plot example predictions with SCC and PearsonR in titles.

Layout: 4M Pred | 4M Target (dashed box) | 1M Cropped Target | 1M EpiFold Crop | Orca 1M

Usage:
    python plot_examples.py                    # plot 6 random examples
    python plot_examples.py --n 10             # plot 10 examples
    python plot_examples.py --indices 0 100 500  # plot specific indices
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.stats import pearsonr

PROJECT_ROOT = "/gpfs/projects/p32700/EpiFold"
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import epifold.metrics


def calc_metrics(pred, target, h=5):
    """Calculate SCC and PearsonR."""
    p = pred.copy().astype(float)
    t = target.copy().astype(float)
    pr = pearsonr(p.flatten(), t.flatten())[0]
    scc = epifold.metrics.calculate_scc(p, t, normalize=False, h=h)
    return scc, pr


def load_data():
    """Load all predictions and targets."""
    epifold_dir = "results/epifold_pred"
    orca_dir = "results/orca_pred"
    
    data = {
        "epi4m_hff_pred": np.load(os.path.join(epifold_dir, "epifold_4m_hff_pred.npy"), mmap_mode="r"),
        "epi4m_h1esc_pred": np.load(os.path.join(epifold_dir, "epifold_4m_h1esc_pred.npy"), mmap_mode="r"),
        "epi4m_hff_target": np.load(os.path.join(epifold_dir, "epifold_4m_hff_target.npy"), mmap_mode="r"),
        "epi4m_h1esc_target": np.load(os.path.join(epifold_dir, "epifold_4m_h1esc_target.npy"), mmap_mode="r"),
        "orca_hff_pred": np.load(os.path.join(orca_dir, "orca_hff_pred.npy"), mmap_mode="r"),
        "orca_h1esc_pred": np.load(os.path.join(orca_dir, "orca_h1esc_pred.npy"), mmap_mode="r"),
        "orca_hff_target": np.load(os.path.join(orca_dir, "orca_hff_targets.npy"), mmap_mode="r"),
        "orca_h1esc_target": np.load(os.path.join(orca_dir, "orca_h1esc_targets.npy"), mmap_mode="r"),
        "intervals_4m": pd.read_csv(os.path.join(epifold_dir, "intervals_4m.csv")),
        "intervals_1m": pd.read_csv(os.path.join(epifold_dir, "intervals_1m.csv")),
        "orca_intervals": pd.read_csv(os.path.join(orca_dir, "orca_test_intervals.csv")),
    }
    
    # Create mapping from EpiFold 1M intervals to Orca indices
    orca_indices = []
    for _, row in data["intervals_1m"].iterrows():
        mask = ((data["orca_intervals"]["chrom"] == row["chrom"]) & 
                (data["orca_intervals"]["start"] == row["start"]) & 
                (data["orca_intervals"]["end"] == row["end"]))
        orca_match = data["orca_intervals"][mask]
        if len(orca_match) > 0:
            orca_indices.append(orca_match.index[0])
        else:
            orca_indices.append(-1)
    data["orca_indices"] = np.array(orca_indices)
    
    return data


def add_dashed_box(ax, crop_start=375, crop_size=250):
    """Add dashed rectangle to indicate center crop region."""
    rect = patches.Rectangle(
        (crop_start, crop_start), crop_size, crop_size,
        linewidth=1, edgecolor='black', facecolor='none', linestyle='--'
    )
    ax.add_patch(rect)


def plot_example(data, idx, output_dir, fmt="png"):
    """Plot a single example."""
    
    intervals = data["intervals_4m"]
    chrom = intervals.iloc[idx]["chrom"]
    start_4m = intervals.iloc[idx]["start"]
    end_4m = intervals.iloc[idx]["end"]
    
    orca_idx = data["orca_indices"][idx]
    interval_1m = data["intervals_1m"].iloc[idx]
    start_1m = interval_1m["start"]
    end_1m = interval_1m["end"]
    
    # Load 4M data
    epi_hff_4m = data["epi4m_hff_pred"][idx, 0].copy()
    epi_h1esc_4m = data["epi4m_h1esc_pred"][idx, 0].copy()
    target_hff_4m = data["epi4m_hff_target"][idx].copy()
    target_h1esc_4m = data["epi4m_h1esc_target"][idx].copy()
    
    # 1M crop from 4M
    epi_hff_crop = epi_hff_4m[375:625, 375:625]
    epi_h1esc_crop = epi_h1esc_4m[375:625, 375:625]
    target_hff_crop = target_hff_4m[375:625, 375:625]
    target_h1esc_crop = target_h1esc_4m[375:625, 375:625]
    
    # Orca 1M (aligned by genomic coordinates)
    orca_hff = data["orca_hff_pred"][orca_idx].copy()
    orca_h1esc = data["orca_h1esc_pred"][orca_idx].copy()
    orca_target_hff = data["orca_hff_target"][orca_idx].copy()
    orca_target_h1esc = data["orca_h1esc_target"][orca_idx].copy()
    
    # Calculate metrics
    hff_4m_scc, hff_4m_pr = calc_metrics(epi_hff_4m, target_hff_4m)
    h1esc_4m_scc, h1esc_4m_pr = calc_metrics(epi_h1esc_4m, target_h1esc_4m)
    hff_crop_scc, hff_crop_pr = calc_metrics(epi_hff_crop, target_hff_crop)
    h1esc_crop_scc, h1esc_crop_pr = calc_metrics(epi_h1esc_crop, target_h1esc_crop)
    hff_orca_scc, hff_orca_pr = calc_metrics(orca_hff, orca_target_hff)
    h1esc_orca_scc, h1esc_orca_pr = calc_metrics(orca_h1esc, orca_target_h1esc)
    
    vmin, vmax = -2, 2
    cmap = "RdBu_r"
    
    # Create figure: 2 rows x 5 cols
    fig, axes = plt.subplots(2, 5, figsize=(28, 11))
    
    plot_data = [
        # row 0: HFF
        [
            (epi_hff_4m, f"EpiFold 4M\nSCC={hff_4m_scc:.3f}, r={hff_4m_pr:.3f}"),
            (target_hff_4m, "4M Target"),
            (target_hff_crop, "1M Cropped Target"),
            (epi_hff_crop, f"EpiFold 1M Crop\nSCC={hff_crop_scc:.3f}, r={hff_crop_pr:.3f}"),
            (orca_hff, f"Orca 1M\nSCC={hff_orca_scc:.3f}, r={hff_orca_pr:.3f}"),
        ],
        # row 1: H1ESC
        [
            (epi_h1esc_4m, f"EpiFold 4M\nSCC={h1esc_4m_scc:.3f}, r={h1esc_4m_pr:.3f}"),
            (target_h1esc_4m, "4M Target"),
            (target_h1esc_crop, "1M Cropped Target"),
            (epi_h1esc_crop, f"EpiFold 1M Crop\nSCC={h1esc_crop_scc:.3f}, r={h1esc_crop_pr:.3f}"),
            (orca_h1esc, f"Orca 1M\nSCC={h1esc_orca_scc:.3f}, r={h1esc_orca_pr:.3f}"),
        ],
    ]
    
    row_labels = ["HFF", "H1ESC"]
    
    for row in range(2):
        for col in range(5):
            mat, title = plot_data[row][col]
            im = axes[row, col].imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap, rasterized=True)
            axes[row, col].set_title(title, fontsize=11)
            
            # Only set ylabel for first column
            if col == 0:
                axes[row, col].set_ylabel(row_labels[row], fontsize=14, fontweight="bold", rotation=0, labelpad=50, va="center")
            
            # Add dashed box to 4M target
            if col == 1:
                add_dashed_box(axes[row, col])
            
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    
    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.012, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("log(O/E)", fontsize=12)
    
    # Suptitle with Orca index for verification
    orca_region = data["orca_intervals"].iloc[orca_idx]
    fig.suptitle(
        f"{chrom}:{start_4m:,}-{end_4m:,}  (1M: {start_1m:,}-{end_1m:,})  [Orca idx={orca_idx}]",
        fontsize=14, fontweight="bold", y=0.98
    )
    
    plt.subplots_adjust(right=0.9, wspace=0.15, hspace=0.3)
    
    out_path = os.path.join(output_dir, f"example_{idx:04d}_{chrom}_{start_4m}_{end_4m}.{fmt}")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Plot example predictions with metrics")
    parser.add_argument("--n", type=int, default=6, help="Number of random examples")
    parser.add_argument("--indices", type=int, nargs="+", help="Specific indices")
    parser.add_argument("--output-dir", type=str, default="results/epifold_pred/examples")
    parser.add_argument("--format", type=str, default="png", choices=["png", "pdf"], help="Output format (png or pdf)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("Loading data...")
    data = load_data()
    n_samples = len(data["intervals_4m"])
    print(f"Total samples: {n_samples}")
    
    if args.indices:
        indices = args.indices
    else:
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(n_samples, size=min(args.n, n_samples), replace=False)
        indices = sorted(indices)
    
    print(f"Plotting {len(indices)} examples: {indices}")
    
    for idx in indices:
        plot_example(data, idx, args.output_dir, args.format)
    
    print(f"\nDone! Saved {len(indices)} examples to {args.output_dir}")


if __name__ == "__main__":
    main()
