import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from joblib import Parallel, delayed
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.expanduser("~"), "EpiFold/src"))
import epifold.metrics

H_SCC = 5
N_JOBS = 20

def calc_metrics(pred, target, h=H_SCC):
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

def process_one(i, epi_pred, epi_target, corigami_pred, corigami_target):
    """Process one sample."""
    # EpiFold 10M full (1000x1000)
    epi_full = epi_pred[i, 0]
    target_full = epi_target[i, :1000, :1000]
    
    # EpiFold 2M crop (center 210x210 to match CoriGAMI 2.1M)
    crop_start = (1000 - 210) // 2  # 395
    crop_size = 210
    epi_crop = epi_full[crop_start:crop_start+crop_size, crop_start:crop_start+crop_size]
    target_crop = target_full[crop_start:crop_start+crop_size, crop_start:crop_start+crop_size]
    
    # CoriGAMI predictions are 256x256, need to resize target to match
    from scipy.ndimage import zoom
    factor = corigami_pred[i].shape[0] / target_crop.shape[0]
    target_resized = zoom(target_crop, factor, order=1)
    
    # Metrics for EpiFold 10M full
    epi_full_scc, epi_full_ins = calc_metrics(epi_full, target_full)
    
    # Metrics for EpiFold 2M crop
    epi_crop_scc, epi_crop_ins = calc_metrics(epi_crop, target_crop)
    
    # Metrics for CoriGAMI (vs resized target)
    corigami_scc, corigami_ins = calc_metrics(corigami_pred[i], target_resized)
    
    return {
        "epifold_10m_full_scc": epi_full_scc,
        "epifold_10m_full_ins_pearson": epi_full_ins,
        "epifold_2m_cropped_scc": epi_crop_scc,
        "epifold_2m_cropped_ins_pearson": epi_crop_ins,
        "corigami_scc": corigami_scc,
        "corigami_ins_pearson": corigami_ins,
    }

def main():
    # Load data
    print("Loading data...")
    epi_pred = np.load("results/epifold_pred/epifold_10m_pred.npy", mmap_mode="r")
    epi_target = np.load("results/epifold_pred/epifold_10m_target.npy", mmap_mode="r")
    corigami_pred = np.load("results/corigami_pred/corigami_imr90_predictions.npy", mmap_mode="r")
    
    # Load intervals
    intervals_10m = pd.read_csv("results/epifold_pred/intervals_10m.csv")
    intervals_2m = pd.read_csv("results/epifold_pred/intervals_2m.csv")
    
    # Get valid indices (original_idx in intervals_10m corresponds to CoriGAMI indices)
    valid_indices = intervals_10m["original_idx"].values
    
    # Align CoriGAMI predictions to EpiFold predictions
    corigami_aligned = corigami_pred[valid_indices]
    
    n_samples = len(valid_indices)
    print(f"Processing {n_samples} samples...")
    
    # Compute metrics in parallel
    results = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(process_one)(i, epi_pred, epi_target, corigami_aligned, None)
        for i in tqdm(range(n_samples), desc="Computing metrics")
    )
    
    metrics_df = pd.DataFrame(results)
    
    # Add interval info
    metrics_df["chrom"] = intervals_2m["chrom"].values
    metrics_df["start"] = intervals_2m["start"].values
    metrics_df["end"] = intervals_2m["end"].values
    
    # Save metrics
    output_path = "results/epifold_pred/metrics_IMR90.csv"
    metrics_df.to_csv(output_path, index=False)
    print(f"\nSaved metrics to {output_path}")
    
    # Print summary
    print("\n=== Summary ===")
    print(f"EpiFold 10M Full - SCC: {metrics_df['epifold_10m_full_scc'].mean():.4f}, Insulation Pearson: {metrics_df['epifold_10m_full_ins_pearson'].mean():.4f}")
    print(f"EpiFold 2M Cropped - SCC: {metrics_df['epifold_2m_cropped_scc'].mean():.4f}, Insulation Pearson: {metrics_df['epifold_2m_cropped_ins_pearson'].mean():.4f}")
    print(f"CoriGAMI - SCC: {metrics_df['corigami_scc'].mean():.4f}, Insulation Pearson: {metrics_df['corigami_ins_pearson'].mean():.4f}")

if __name__ == "__main__":
    main()
