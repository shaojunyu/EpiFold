#!/usr/bin/env python
"""Compare new EpiFold 2M seq+chip models with Akita on test regions.

Usage:
    PYTHONPATH=src python manuscript/benchmark/akita/compare_new_models.py \
        --n_regions 500 --output_dir manuscript/benchmark/results
"""
import argparse
import os
import sys
import glob
import warnings

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr
from joblib import Parallel, delayed
import tqdm

# Add EpiFold source to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
import epifold.metrics
from epifold.lighting import EpiFoldLightning
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import SequenceFeatureSource, BigWigFeatureSource, CoolFeatureSource

from cooltools.lib.numutils import set_diag

warnings.filterwarnings("ignore")


def from_upper_triu(vector_repr, matrix_len, num_diags):
    """Convert upper-triangular vector to symmetric matrix with NaN on close diags."""
    z = np.zeros((matrix_len, matrix_len))
    triu_tup = np.triu_indices(matrix_len, num_diags)
    z[triu_tup] = vector_repr
    for i in range(-num_diags + 1, num_diags):
        set_diag(z, np.nan, i)
    return z + z.T


# hg38 chromosome sizes for chr11 and chr12 (used by Akita test set)
CHR_SIZES = {"chr11": 135086622, "chr12": 133275309}


def build_intervals(regions_df, window_size):
    """Create 2M intervals centered on the given 1M Akita regions.
    
    Filters out intervals that go outside chromosome boundaries.
    Returns (intervals_df, valid_mask).
    """
    intervals = []
    valid_mask = []
    half = window_size // 2
    for _, row in regions_df.iterrows():
        center = (row["start"] + row["stop"]) // 2
        new_start = center - half
        new_stop = center + half
        is_valid = new_start >= 0
        if row["chr"] in CHR_SIZES:
            is_valid = is_valid and new_stop <= CHR_SIZES[row["chr"]]
        intervals.append({
            "chrom": row["chr"],
            "start": new_start,
            "end": new_stop,
        })
        valid_mask.append(is_valid)
    return pd.DataFrame(intervals), np.array(valid_mask)


def compute_region_metrics(epifold_pred, akita_pred_utri, target_utri,
                           akita_sample_id, num_diags=2):
    """Compute per-region Pearson r and SCC.
    
    - epifold_pred: (N_bins, N_bins) full 2D matrix
    - akita_pred_utri: upper-tri format for this region
    - target_utri: upper-tri format for this region
    - akita_sample_id set to 0 (HFF) or 1 (H1ESC)
    """
    N = epifold_pred.shape[0]

    # Convert Akita pred and target from upper-tri to 2D matrix
    akita_pred_mat = from_upper_triu(
        akita_pred_utri[:, akita_sample_id], matrix_len=N, num_diags=num_diags
    )
    target_mat = from_upper_triu(
        target_utri[:, akita_sample_id], matrix_len=N, num_diags=num_diags
    )

    # NaN the close diagonals in EpiFold pred too (for fair comparison)
    epifold_pred = epifold_pred.copy()
    for j in range(-num_diags + 1, num_diags):
        set_diag(epifold_pred, np.nan, j)

    target_flat = np.nan_to_num(target_mat.flatten())
    epifold_flat = np.nan_to_num(epifold_pred.flatten())
    akita_flat = np.nan_to_num(akita_pred_mat.flatten())

    epifold_pearson = pearsonr(target_flat, epifold_flat)[0]
    akita_pearson = pearsonr(target_flat, akita_flat)[0]

    epifold_scc = epifold.metrics.calculate_scc(
        np.exp(np.nan_to_num(epifold_pred)),
        np.exp(np.nan_to_num(target_mat)),
        normalize=False, h=5,
    )
    akita_scc = epifold.metrics.calculate_scc(
        np.exp(np.nan_to_num(akita_pred_mat)),
        np.exp(np.nan_to_num(target_mat)),
        normalize=False, h=5,
    )

    return {
        "epifold_pearson": epifold_pearson,
        "akita_pearson": akita_pearson,
        "epifold_scc": epifold_scc,
        "akita_scc": akita_scc,
    }


def compute_crop_metrics(epifold_pred, akita_pred_utri, target_utri,
                         akita_sample_id, crop_size, num_diags=2):
    """Crop the center 'crop_size x crop_size' of both predictions and compute metrics."""
    N = epifold_pred.shape[0]
    start = (N - crop_size) // 2
    end = start + crop_size

    epifold_crop = epifold_pred[start:end, start:end].copy()

    # Convert Akita pred/target to 2D and crop
    akita_pred_mat = from_upper_triu(
        akita_pred_utri[:, akita_sample_id], matrix_len=N, num_diags=num_diags
    )
    target_mat = from_upper_triu(
        target_utri[:, akita_sample_id], matrix_len=N, num_diags=num_diags
    )

    akita_pred_crop = akita_pred_mat[start:end, start:end].copy()
    target_crop = target_mat[start:end, start:end].copy()

    # NaN close diagonals
    for j in range(-num_diags + 1, num_diags):
        set_diag(epifold_crop, np.nan, j)
        set_diag(akita_pred_crop, np.nan, j)
        set_diag(target_crop, np.nan, j)

    epifold_flat = np.nan_to_num(epifold_crop.flatten())
    akita_flat = np.nan_to_num(akita_pred_crop.flatten())
    target_flat = np.nan_to_num(target_crop.flatten())

    epifold_pearson = pearsonr(target_flat, epifold_flat)[0]
    akita_pearson = pearsonr(target_flat, akita_flat)[0]

    epifold_scc = epifold.metrics.calculate_scc(
        np.exp(np.nan_to_num(epifold_crop)),
        np.exp(np.nan_to_num(target_crop)),
        normalize=False, h=max(1, h_from_size(crop_size)),
    )
    akita_scc = epifold.metrics.calculate_scc(
        np.exp(np.nan_to_num(akita_pred_crop)),
        np.exp(np.nan_to_num(target_crop)),
        normalize=False, h=max(1, h_from_size(crop_size)),
    )

    return {
        f"epifold_pearson_crop{crop_size}": epifold_pearson,
        f"akita_pearson_crop{crop_size}": akita_pearson,
        f"epifold_scc_crop{crop_size}": epifold_scc,
        f"akita_scc_crop{crop_size}": akita_scc,
    }


def h_from_size(size):
    """Choose h parameter for SCC based on matrix size (heuristic)."""
    if size <= 100:
        return 1
    elif size <= 250:
        return 2
    else:
        return 5


def run_epifold_prediction(model_dir, intervals_df, device=0):
    """Load an EpiFold model and run prediction on given intervals."""
    # Load model config
    with open(os.path.join(model_dir, "lightning_logs/hparams.yaml")) as f:
        config = yaml.safe_load(f)

    data_params = config["data_params"]
    model_params = config["model_params"]

    base = os.path.expanduser("~/EpiFold")

    # Build input sources
    input_sources = [SequenceFeatureSource(genome="hg38")]

    bw_files = data_params.get("bw_files", None)
    if bw_files:
        bw_paths = [os.path.join(base, f) if not f.startswith("/") else f for f in bw_files]
        input_sources.append(BigWigFeatureSource(bw_paths))

    # Build target source
    cool_files = data_params["cool_files"]
    cool_paths = [os.path.join(base, f) if not f.startswith("/") else f for f in cool_files]
    target_source = CoolFeatureSource(
        cool_paths,
        resolution=data_params["resolution"],
        normalization=data_params.get("target_normalization", "akita"),
        crop_size=data_params.get("target_crop_size", 0),
    )

    # Build dataset
    ds = ChromatinInteractionDataset(
        intervals=intervals_df,
        input_sources=input_sources,
        target_source=target_source,
    )

    # Find best checkpoint (highest val_pearson, tie-break by lowest val_loss)
    ckpt_files = glob.glob(os.path.join(model_dir, "lightning_logs/checkpoints/epoch*.ckpt"))
    if not ckpt_files:
        ckpt_files = glob.glob(os.path.join(model_dir, "lightning_logs/checkpoints/last.ckpt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoints found in {model_dir}/lightning_logs/checkpoints/")
    
    # Parse checkpoint filenames to pick the one with highest val_pearson
    def ckpt_key(path):
        base = os.path.basename(path)
        # Format: epoch=N-step=M-val_loss=X.YYYY-val_pearson=Z.ZZZZ.ckpt
        try:
            parts = base.split("-")
            pearson = float([p for p in parts if p.startswith("val_pearson=")][0].split("=")[1].rstrip(".ckpt"))
            loss = float([p for p in parts if p.startswith("val_loss=")][0].split("=")[1])
            return (pearson, -loss)  # higher pearson, lower loss
        except (IndexError, ValueError):
            return (0, 0)
    
    best_ckpt = max(ckpt_files, key=ckpt_key)
    print(f"  Loading checkpoint: {os.path.basename(best_ckpt)}")

    # Load model
    model = EpiFoldLightning.load_from_checkpoint(best_ckpt)
    model.eval()

    # Predict
    preds = model.predict_on_dataset(ds, devices=[device], batch_size=8)
    return preds


def main():
    parser = argparse.ArgumentParser(description="Compare EpiFold 2M models with Akita")
    parser.add_argument("--n_regions", type=int, default=500,
                        help="Number of random test regions (default: 500)")
    parser.add_argument("--output_dir", type=str, default="manuscript/benchmark/results",
                        help="Output directory for results")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--device", type=int, default=0,
                        help="GPU device ID")
    parser.add_argument("--n_jobs", type=int, default=8,
                        help="Number of parallel jobs for metrics computation")
    parser.add_argument("--skip_prediction", action="store_true",
                        help="Skip prediction and only run analysis (use cached predictions)")
    args = parser.parse_args()

    np.random.seed(args.seed)

    base = os.path.expanduser("~/EpiFold")
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Load Akita test data ---
    print("Loading Akita test data...")
    results_dir = os.path.join(os.getcwd(), "manuscript/benchmark/results")
    akita_pred = np.load(os.path.join(results_dir, "akita_test_pred.npy"))
    akita_target = np.load(os.path.join(results_dir, "akita_test_target.npy"))
    test_regions = pd.read_csv(os.path.join(results_dir, "akita_test_regions.csv"))
    print(f"  Akita pred: {akita_pred.shape}, target: {akita_target.shape}, regions: {test_regions.shape}")

    # --- Filter regions where 2M window fits in chromosome ---
    print("Filtering regions to fit 2M window...")
    # Use HFF config to determine window size
    with open(os.path.join(base, "tmp/akita/EpiFold_HFF_train_output_seq_chip/lightning_logs/hparams.yaml")) as f:
        hff_config = yaml.safe_load(f)
    window_size = hff_config["data_params"]["window_size"]
    _, valid_mask = build_intervals(test_regions, window_size)
    valid_original_indices = np.where(valid_mask)[0]
    valid_test_regions = test_regions.iloc[valid_original_indices].reset_index(drop=True)
    valid_akita_pred = akita_pred[valid_original_indices]
    valid_akita_target = akita_target[valid_original_indices]
    print(f"  Valid regions: {len(valid_test_regions)} / {len(test_regions)}")

    # --- Randomly select regions ---
    n_total = len(valid_test_regions)
    n_select = min(args.n_regions, n_total)
    selected_indices = np.random.choice(n_total, size=n_select, replace=False)
    selected_indices = np.sort(selected_indices)
    selected_regions = valid_test_regions.iloc[selected_indices].reset_index(drop=True)
    akita_pred_sel = valid_akita_pred[selected_indices]   # (n_select, 99681, 2)
    akita_target_sel = valid_akita_target[selected_indices]  # (n_select, 99681, 2)
    print(f"  Selected {n_select} regions (random seed={args.seed})")

    # --- Model configs ---
    model_configs = {
        "HFF": {
            "dir": os.path.join(base, "tmp/akita/EpiFold_HFF_train_output_seq_chip"),
            "sample_id": 0,  # Akita index 0 = HFF
            "cell_line": "HFF",
        },
        "H1ESC": {
            "dir": os.path.join(base, "tmp/akita/EpiFold_H1ESC_train_output_seq_chip"),
            "sample_id": 1,  # Akita index 1 = H1hESC
            "cell_line": "H1ESC",
        },
    }

    # --- Run predictions ---
    preds_file_hff = os.path.join(args.output_dir, "new_hff_pred.npy")
    preds_file_h1esc = os.path.join(args.output_dir, "new_h1esc_pred.npy")

    for name, cfg in model_configs.items():
        pred_file = preds_file_hff if name == "HFF" else preds_file_h1esc
        if args.skip_prediction and os.path.exists(pred_file):
            print(f"\nLoading cached {name} predictions from {pred_file}...")
            preds = np.load(pred_file)
        else:
            print(f"\n{'='*60}")
            print(f"Running EpiFold {name} predictions...")
            # Build 2M intervals centered on selected Akita regions
            with open(os.path.join(cfg["dir"], "lightning_logs/hparams.yaml")) as f:
                config = yaml.safe_load(f)
            ws = config["data_params"]["window_size"]
            print(f"  Window size: {ws}, creating intervals...")
            intervals_df, _ = build_intervals(selected_regions, ws)

            preds = run_epifold_prediction(cfg["dir"], intervals_df, device=args.device)
            np.save(pred_file, preds)
            print(f"  Saved predictions: {preds.shape}")
        print(f"  {name} prediction shape: {preds.shape}")

    # Load all predictions
    hff_preds = np.load(preds_file_hff)
    h1esc_preds = np.load(preds_file_h1esc)

    # --- Compute metrics for each region ---
    # akita_pred_sel and akita_target_sel are pre-selected above

    # EpiFold 2M output: center-crop from 936x936 to 448x448
    out_size_2m = hff_preds.shape[-1]  # 936
    crop_full_size = 448
    center_start = (out_size_2m - crop_full_size) // 2  # 244
    center_end = center_start + crop_full_size          # 692

    # Crop sizes for middle-section comparison
    crop_sizes = [448, 336, 224, 112]

    print(f"\n{'='*60}")
    print("Computing per-region metrics...")

    results_all = {}
    for name, cfg in model_configs.items():
        preds = hff_preds if name == "HFF" else h1esc_preds
        sample_id = cfg["sample_id"]

        print(f"\n  {name} ({cfg['cell_line']})...")
        metrics_list = []

        def calc_metrics(i):
            epifold_full = preds[i, 0]  # n_tasks=1, shape (936, 936)

            # Center-crop to 448x448 to match Akita
            epifold_448 = epifold_full[center_start:center_end, center_start:center_end]

            row = compute_region_metrics(
                epifold_448,
                akita_pred_sel[i],
                akita_target_sel[i],
                akita_sample_id=sample_id,
            )

            # Middle crop comparisons
            for cs in crop_sizes[1:]:  # skip 448 (already computed)
                crop_metrics = compute_crop_metrics(
                    epifold_448,
                    akita_pred_sel[i],
                    akita_target_sel[i],
                    akita_sample_id=sample_id,
                    crop_size=cs,
                )
                row.update(crop_metrics)

            return row

        results = Parallel(n_jobs=args.n_jobs, backend="loky")(
            delayed(calc_metrics)(i) for i in tqdm.tqdm(range(len(preds)), desc=f"  {name}")
        )

        # Build DataFrame
        res_df = selected_regions.copy()
        for key in results[0]:
            res_df[key] = [r[key] for r in results]
        results_all[name] = res_df

        # Save CSV
        csv_path = os.path.join(args.output_dir, f"{name}_vs_akita_comparison.csv")
        res_df.to_csv(csv_path, index=False)
        print(f"  Saved: {csv_path}")

    # --- Summary statistics ---
    print(f"\n{'='*60}")
    print("SUMMARY STATISTICS")
    print(f"{'='*60}")

    for name in model_configs:
        res_df = results_all[name]
        print(f"\n{name} (n={len(res_df)} regions):")
        print(f"  {'Metric':<35} {'EpiFold':>10} {'Akita':>10} {'Δ':>10} {'Δ%':>10}")
        print(f"  {'-'*75}")

        metric_pairs = [
            ("PearsonR", "epifold_pearson", "akita_pearson"),
            ("SCC", "epifold_scc", "akita_scc"),
        ]
        for cs in crop_sizes[1:]:
            metric_pairs.append(
                (f"PearsonR_crop{cs}", f"epifold_pearson_crop{cs}", f"akita_pearson_crop{cs}")
            )
            metric_pairs.append(
                (f"SCC_crop{cs}", f"epifold_scc_crop{cs}", f"akita_scc_crop{cs}")
            )

        for label, epi_col, ak_col in metric_pairs:
            epi_mean = res_df[epi_col].mean()
            ak_mean = res_df[ak_col].mean()
            delta = epi_mean - ak_mean
            delta_pct = (delta / ak_mean * 100) if ak_mean != 0 else float("inf")
            print(f"  {label:<35} {epi_mean:10.4f} {ak_mean:10.4f} {delta:10.4f} {delta_pct:9.1f}%")

    # --- Summary text file ---
    summary_path = os.path.join(args.output_dir, "new_models_vs_akita_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Comparison: New EpiFold 2M (seq+chip) vs Akita\n")
        f.write(f"Random regions: {n_select} (seed={args.seed})\n")
        f.write(f"{'='*60}\n\n")
        for name in model_configs:
            f.write(f"Model: {name}\n")
            f.write(f"Training dir: {model_configs[name]['dir']}\n")
            res_df = results_all[name]
            f.write(f"{'Metric':<35} {'EpiFold_mean':>12} {'Akita_mean':>12} {'Δ':>10} {'Δ%':>10}\n")
            f.write(f"{'-'*80}\n")
            for label, epi_col, ak_col in metric_pairs:
                epi_mean = res_df[epi_col].mean()
                ak_mean = res_df[ak_col].mean()
                delta = epi_mean - ak_mean
                delta_pct = (delta / ak_mean * 100) if ak_mean != 0 else float("inf")
                f.write(f"{label:<35} {epi_mean:12.4f} {ak_mean:12.4f} {delta:10.4f} {delta_pct:9.1f}%\n")
            f.write("\n")
    print(f"\nSaved summary: {summary_path}")

    # --- Example plots ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Find best and median EpiFold regions for each cell line
    for name, cfg in model_configs.items():
        res_df = results_all[name]
        preds = hff_preds if name == "HFF" else h1esc_preds
        sample_id = cfg["sample_id"]

        # Pick 2 example regions: one with highest EpiFold PearsonR, one median
        best_idx = res_df["epifold_pearson"].idxmax()
        med_idx = res_df["epifold_pearson"].abs().sort_values().index[len(res_df) // 2]

        for label, idx in [("best", best_idx), ("median", med_idx)]:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=150,
                                     constrained_layout=True)

            epifold_full = preds[idx, 0]
            epifold_448 = epifold_full[center_start:center_end, center_start:center_end]

            akita_pred_mat = from_upper_triu(
                akita_pred_sel[idx][:, sample_id], matrix_len=448, num_diags=2
            )
            target_mat = from_upper_triu(
                akita_target_sel[idx][:, sample_id], matrix_len=448, num_diags=2
            )

            epifold_copy = epifold_448.copy()
            for j in range(-1, 2):
                set_diag(epifold_copy, np.nan, j)

            epi_pr = res_df.loc[idx, "epifold_pearson"]
            ak_pr = res_df.loc[idx, "akita_pearson"]
            epi_scc = res_df.loc[idx, "epifold_scc"]
            ak_scc = res_df.loc[idx, "akita_scc"]

            vmin, vmax = -2, 2

            im0 = axes[0].imshow(target_mat, vmin=vmin, vmax=vmax, cmap="RdBu_r")
            axes[0].set_title("Target (Ground Truth)", fontsize=11)

            im1 = axes[1].imshow(epifold_copy, vmin=vmin, vmax=vmax, cmap="RdBu_r")
            axes[1].set_title(
                f"EpiFold {name} 2M\nPearsonR={epi_pr:.3f}  SCC={epi_scc:.3f}", fontsize=10
            )

            im2 = axes[2].imshow(akita_pred_mat, vmin=vmin, vmax=vmax, cmap="RdBu_r")
            axes[2].set_title(
                f"Akita\nPearsonR={ak_pr:.3f}  SCC={ak_scc:.3f}", fontsize=10
            )

            for ax in axes:
                ax.set_xticks([])
                ax.set_yticks([])

            region = selected_regions.iloc[idx]
            fig.suptitle(
                f"{cfg['cell_line']}  {region['chr']}:{region['start']}-{region['stop']}  (rank: {label})",
                fontsize=12, fontweight="bold",
            )

            cbar = fig.colorbar(im2, ax=axes, shrink=0.85, pad=0.02)
            cbar.set_label("log(obs/exp)", fontsize=9)

            plot_path = os.path.join(args.output_dir, f"{name}_{label}_example.png")
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved plot: {plot_path}")

    print(f"\n{'='*60}")
    print("Done!")


if __name__ == "__main__":
    main()
