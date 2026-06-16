import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.ndimage import zoom

sys.path.insert(0, os.path.join(os.path.expanduser("~"), "EpiFold/src"))
import epifold.metrics


def calc_metrics(pred, target, h=5):
    """Calculate SCC and insulation score Pearson correlation."""
    p = pred.copy().astype(float)
    t = target.copy().astype(float)
    
    # SCC: need to convert from log2 to linear space
    scc = epifold.metrics.calculate_scc(np.exp2(p), np.exp2(t), normalize=False, h=h)
    
    # Insulation score Pearson correlation
    ins_pred = epifold.metrics.insulation_score_from_matrix(np.int16(2**p), window=30, boundary_mode='compute')
    ins_ref = epifold.metrics.insulation_score_from_matrix(np.int16(2**t), window=30, boundary_mode='compute')
    ins_pearson = np.corrcoef(ins_pred, ins_ref)[0, 1]
    
    return scc, ins_pearson


def load_data():
    """Load all predictions and targets."""
    epi_pred = np.load("results/epifold_pred/epifold_10m_pred.npy", mmap_mode="r")
    epi_target = np.load("results/epifold_pred/epifold_10m_target.npy", mmap_mode="r")
    corigami_pred = np.load("results/corigami_pred/corigami_imr90_predictions.npy", mmap_mode="r")
    
    intervals_10m = pd.read_csv("results/epifold_pred/intervals_10m.csv")
    intervals_2m = pd.read_csv("results/epifold_pred/intervals_2m.csv")
    corigami_metrics = pd.read_csv("results/corigami_pred/corigami_imr90_comparison_metrics.csv")
    
    # Get valid indices for CoriGAMI alignment
    valid_indices = intervals_10m["original_idx"].values
    corigami_aligned = corigami_pred[valid_indices]
    corigami_metrics_aligned = corigami_metrics.iloc[valid_indices].reset_index(drop=True)
    
    return {
        "epi_pred": epi_pred,
        "epi_target": epi_target,
        "corigami_pred": corigami_aligned,
        "corigami_metrics": corigami_metrics_aligned,
        "intervals_10m": intervals_10m,
        "intervals_2m": intervals_2m,
    }


def add_dashed_box(ax, crop_start=375, crop_size=250):
    """Add dashed rectangle to indicate center crop region."""
    rect = patches.Rectangle(
        (crop_start, crop_start), crop_size, crop_size,
        linewidth=1, edgecolor='black', facecolor='none', linestyle='--'
    )
    ax.add_patch(rect)


def plot_example(data, idx, output_dir, fmt="png"):
    """Plot a single example."""
    
    intervals_10m = data["intervals_10m"]
    intervals_2m = data["intervals_2m"]
    
    chrom = intervals_10m.iloc[idx]["chrom"]
    start_10m = intervals_10m.iloc[idx]["start"]
    end_10m = intervals_10m.iloc[idx]["end"]
    
    interval_2m = intervals_2m.iloc[idx]
    start_2m = interval_2m["start"]
    end_2m = interval_2m["end"]
    
    # Load data
    epi_full = data["epi_pred"][idx, 0].copy()
    target_full = data["epi_target"][idx, :1000, :1000].copy()
    cori_pred = data["corigami_pred"][idx].copy()
    cori_metrics = data["corigami_metrics"].iloc[idx]
    
    # 2M crop from 10M (center 210x210 to match CoriGAMI 2.1M)
    crop_start = (1000 - 210) // 2  # 395
    crop_size = 210
    epi_crop = epi_full[crop_start:crop_start+crop_size, crop_start:crop_start+crop_size]
    target_crop = target_full[crop_start:crop_start+crop_size, crop_start:crop_start+crop_size]
    
    # Calculate EpiFold metrics
    epi_full_scc, epi_full_ins = calc_metrics(epi_full, target_full)
    epi_crop_scc, epi_crop_ins = calc_metrics(epi_crop, target_crop)
    
    # Get CoriGAMI metrics from CSV
    cori_scc = cori_metrics["corigami_scc"]
    cori_ins = cori_metrics["corigami_insulation_pearson"]
    
    vmin, vmax = 0, 5
    cmap = "Reds"
    
    # Create figure: 1 row x 5 cols
    fig, axes = plt.subplots(1, 5, figsize=(28, 5.5))
    
    plot_data = [
        (epi_full, f"EpiFold 10M\nSCC={epi_full_scc:.3f}, Ins.r={epi_full_ins:.3f}"),
        (target_full, "10M Target"),
        (target_crop, "2M Cropped Target"),
        (epi_crop, f"EpiFold 2M Crop\nSCC={epi_crop_scc:.3f}, Ins.r={epi_crop_ins:.3f}"),
        (cori_pred, f"CoriGAMI\nSCC={cori_scc:.3f}, Ins.r={cori_ins:.3f}"),
    ]
    
    for col in range(5):
        mat, title = plot_data[col]
        im = axes[col].imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap, rasterized=True)
        axes[col].set_title(title, fontsize=11)
        
        # Add dashed box to 10M target
        if col == 1:
            add_dashed_box(axes[col])
        
        axes[col].set_xticks([])
        axes[col].set_yticks([])
    
    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.15, 0.012, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("log(O/E)", fontsize=12)
    
    # Suptitle
    fig.suptitle(
        f"{chrom}:{start_10m:,}-{end_10m:,}  (2M: {start_2m:,}-{end_2m:,})",
        fontsize=14, fontweight="bold", y=0.98
    )
    
    plt.subplots_adjust(right=0.9, wspace=0.15, hspace=0.3)
    
    out_path = os.path.join(output_dir, f"example_{idx:04d}_{chrom}_{start_2m}_{end_2m}.{fmt}")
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
    n_samples = len(data["intervals_10m"])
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
