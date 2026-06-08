import argparse
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
import warnings

# Suppress runtime warnings related to float operations (e.g., overflow)
warnings.filterwarnings('ignore', category=RuntimeWarning)

# Add src to path
ROOT = next(
    p for p in [Path(__file__).resolve(), *Path(__file__).resolve().parents]
    if (p / "src" / "epifold").exists()
)
sys.path.insert(0, str(ROOT / "src"))

import epifold.metrics

WORK_DIR = Path("/projects/b1042/bme4234/epifold/whole_genome_pred")
PRED_DIR = WORK_DIR / "predictions"
CONSENSUS_CSV = WORK_DIR / "consensus_whole_genome_2Mb_5kb.csv"
OUT_DIR = WORK_DIR / "analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_JOBS = 16

def get_center_crop_indices(matrix_size: int, crop_ratio: float = 0.5):
    """
    Calculate start and end indices for cropping the center of a matrix.
    For a 2Mb matrix (400 bins), crop_ratio=0.5 returns indices for the center 1Mb (200 bins).
    """
    crop_size = int(matrix_size * crop_ratio)
    start_idx = (matrix_size - crop_size) // 2
    end_idx = start_idx + crop_size
    return start_idx, end_idx

def calc_scc_for_pair(true_mat, pred_mat, center_start, center_end):
    """Calculate Global SCC and Center 1M SCC for a single matrix pair."""
    # Cast to float32 to prevent float16 overflow in reduce and exp2 operations
    true_mat = true_mat.astype(np.float32)
    pred_mat = pred_mat.astype(np.float32)
    
    true_linear = np.exp2(true_mat.mean(0))
    pred_linear = np.exp2(pred_mat.mean(0))
    
    # 1. Global SCC (Whole 2Mb)
    scc_global = epifold.metrics.calculate_scc(true_linear, pred_linear)
    
    # 2. Center SCC (Center 1Mb)
    true_center = true_linear[center_start:center_end, center_start:center_end]
    pred_center = pred_linear[center_start:center_end, center_start:center_end]
    
    # Only calculate SCC if the center is not completely empty/zero
    if np.sum(true_center) > 0 and np.sum(pred_center) > 0:
        scc_center = epifold.metrics.calculate_scc(true_center, pred_center)
    else:
        scc_center = np.nan
        
    return scc_global, scc_center

def process_single_interval(i, targets, preds_chip, preds_only, center_start, center_end, interval_row, sample, mark):
    """Helper function to process a single interval for parallel execution"""
    target = targets[i]
    pred_c = preds_chip[i]
    pred_o = preds_only[i]
    
    # Calc for seq_chip
    chip_global, chip_center = calc_scc_for_pair(
        target, pred_c, center_start, center_end
    )
    # Calc for seq_only
    only_global, only_center = calc_scc_for_pair(
        target, pred_o, center_start, center_end
    )
    
    return {
        'sample': sample,
        'mark': mark,
        'chrom': interval_row['chrom'],
        'start': interval_row['start'],
        'end': interval_row['end'],
        'scc_global_chip': chip_global,
        'scc_global_only': only_global,
        'scc_center_chip': chip_center,
        'scc_center_only': only_center,
        'delta_scc_global': chip_global - only_global if chip_global is not np.nan and only_global is not np.nan else np.nan,
        'delta_scc_center': chip_center - only_center if chip_center is not np.nan and only_center is not np.nan else np.nan,
    }

def main():
    parser = argparse.ArgumentParser(description="Compute SCC for a single sample and mark.")
    parser.add_argument("--sample", type=str, required=True, help="Cell line sample name (e.g., K562)")
    parser.add_argument("--mark", type=str, required=True, help="Histone mark (e.g., H3K27ac)")
    args = parser.parse_args()

    sample = args.sample
    mark = args.mark

    print("Loading consensus intervals...")
    if not CONSENSUS_CSV.exists():
        raise FileNotFoundError(f"Missing consensus intervals: {CONSENSUS_CSV}")
    intervals_df = pd.read_csv(CONSENSUS_CSV)
    
    chip_file = PRED_DIR / f"{sample}_{mark}_5k_2MB_seq_chip.npz"
    only_file = PRED_DIR / f"{sample}_{mark}_5k_2MB_seq_only.npz"

    if not (chip_file.exists() and only_file.exists()):
        print(f"Error: Missing prediction files for {sample} {mark}.")
        print(f"Expected: {chip_file} and {only_file}")
        sys.exit(1)

    print(f"\nLoading predictions for {sample} {mark}...")
    try:
        data_chip = np.load(chip_file)
        data_only = np.load(only_file)
    except Exception as e:
        print(f"Error loading {sample} {mark}: {e}")
        sys.exit(1)

    # true targets are the same for both, but we take it from chip_file 
    if 'targets' not in data_chip:
        print(f"Error: No targets found in {chip_file.name}. Run predict without --skip_targets.")
        sys.exit(1)
        
    targets = data_chip['targets']
    preds_chip = data_chip['preds']
    preds_only = data_only['preds']
    
    n_samples = len(targets)
    if n_samples != len(intervals_df):
        print(f"Warning: Interval count mismatch for {sample} {mark}: {n_samples} vs {len(intervals_df)}")
        n_samples = min(n_samples, len(intervals_df))
        
    # Get matrix size (e.g., 400 for 2Mb at 5kb resolution)
    matrix_size = targets.shape[-1]
    
    # We want the center 1Mb out of 2Mb, which is a 0.5 ratio
    center_start, center_end = get_center_crop_indices(matrix_size, crop_ratio=0.5)
    
    # Parallel execution
    gen = Parallel(n_jobs=N_JOBS, return_as="generator")(
        delayed(process_single_interval)(
            i, targets, preds_chip, preds_only, 
            center_start, center_end, 
            intervals_df.iloc[i], sample, mark
        )
        for i in range(n_samples)
    )
    
    rows = list(tqdm(gen, total=n_samples, desc=f"Calculating SCC", leave=False))
        
    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / f"{sample}_{mark}_delta_scc.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved landscape to: {out_csv}")

if __name__ == "__main__":
    main()
