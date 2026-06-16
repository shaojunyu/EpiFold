import os
import sys
import numpy as np
import pandas as pd
import yaml
import glob

sys.path.append(os.path.join(os.path.expanduser("~"), "EpiFold/src"))
import epifold.data.dataset
import epifold.lighting

from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import (
    SequenceFeatureSource,
    BigWigFeatureSource,
    CoolFeatureSource,
)

WINDOW_SIZE = 10_000_000

HG38_CHROM_SIZES = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
    "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
    "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
    "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
    "chr21": 46709983, "chr22": 50818468, "chrX": 156040895, "chrY": 57227415,
}

def expand_intervals_to_10mb(test_df):
    """Expand 2Mb intervals to 10Mb. Drop intervals that exceed chromosome boundary."""
    expanded = []
    dropped = 0
    for _, row in test_df.iterrows():
        chrom = row["chrom"]
        start = row["start"]
        end = row["end"]
        center = (start + end) // 2
        chrom_len = HG38_CHROM_SIZES.get(chrom, 0)
        
        new_start = center - WINDOW_SIZE // 2
        new_end = new_start + WINDOW_SIZE
        
        # Drop if exceeds chromosome boundary
        if new_start < 0 or new_end > chrom_len:
            dropped += 1
            continue
        
        expanded.append({
            "chrom": chrom,
            "start": new_start,
            "end": new_end,
            "original_idx": row.name,
            "diag_NA_rate": row.get("diag_NA_rate", 0.0)
        })
    
    if dropped > 0:
        print(f"Dropped {dropped} intervals exceeding chromosome boundary")
    return pd.DataFrame(expanded)

def main():
    # Load CoriGAMI benchmark intervals
    test_df = pd.read_csv("IMR90_intervals.csv")
    test_df = test_df[test_df["chrom"] == "chr15"].reset_index(drop=True)
    print(f"Test samples: {len(test_df)}")
    
    base_dir = os.path.expanduser("~/EpiFold")
    res_dir = os.path.join(base_dir, "tmp/corigami/EpiFold_IMR90_10M")
    
    hparams = yaml.safe_load(open(os.path.join(res_dir, "lightning_logs/hparams.yaml"), "r"))
    
    # Expand intervals to 10Mb, drop out-of-bound ones
    expanded_df = expand_intervals_to_10mb(test_df)
    valid_indices = expanded_df["original_idx"].values
    print(f"Valid intervals: {len(expanded_df)} / {len(test_df)}")
    
    # Dataset for prediction (10Mb windows)
    ds = ChromatinInteractionDataset(
        intervals=expanded_df[["chrom", "start", "end"]].reset_index(drop=True),
        input_sources=[
            SequenceFeatureSource(genome="hg38"),
            BigWigFeatureSource(
                [os.path.join(base_dir, f) for f in hparams["data_params"]["bw_files"]]
            ),
        ],
        target_source=CoolFeatureSource(
            file_paths=[os.path.join(base_dir, f) for f in hparams["data_params"]["cool_files"]],
            resolution=hparams["data_params"]["resolution"],
            normalization=hparams["data_params"]["target_normalization"],
            crop_size=hparams["data_params"]["target_crop_size"],
        ),
    )
    
    # Fetch targets
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=min(8, os.cpu_count() or 1))
    _, t0 = ds[0]
    n = len(ds)
    h, w = t0.shape[-2], t0.shape[-1]
    target = np.empty((n, h, w), dtype=np.float32)
    offset = 0
    for _, t in loader:
        b = t.shape[0]
        target[offset:offset + b] = t.numpy()[:, 0]
        offset += b
    
    # Find best checkpoint
    checkpoints = glob.glob(os.path.join(res_dir, "lightning_logs/checkpoints/e*.ckpt"))
    if not checkpoints:
        checkpoints = glob.glob(os.path.join(res_dir, "lightning_logs/checkpoints/last.ckpt"))
    best_checkpoint = sorted(checkpoints, key=lambda x: float(x.split("val_loss=")[1].split("-")[0]))[0]
    print(f"Best checkpoint: {best_checkpoint}")
    
    # Predict
    model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(best_checkpoint)
    model.eval()
    pred = model.predict_on_dataset(ds, batch_size=2, devices=[0])
    
    print(f"Prediction shape: {pred.shape}")
    print(f"Target shape: {target.shape}")
    
    # Save results
    output_dir = "results/epifold_pred"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nSaving predictions to {output_dir}...")
    np.save(os.path.join(output_dir, "epifold_10m_pred.npy"), pred)
    np.save(os.path.join(output_dir, "epifold_10m_target.npy"), target)
    expanded_df.to_csv(os.path.join(output_dir, "intervals_10m.csv"), index=False)
    test_df.loc[valid_indices].reset_index(drop=True).to_csv(os.path.join(output_dir, "intervals_2m.csv"), index=False)
    
    print(f"Pred shape: {pred.shape}")
    print(f"Target shape: {target.shape}")
    print("Done!")

if __name__ == "__main__":
    main()
