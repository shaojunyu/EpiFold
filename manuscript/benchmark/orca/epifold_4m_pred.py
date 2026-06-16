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
    CoolFeatureSource,
    OrcaAuxFeatureSource,
)

WINDOW_SIZE = 4_000_000

HG38_CHROM_SIZES = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555,
    "chr5": 181538259, "chr6": 170805979, "chr7": 159345973, "chr8": 145138636,
    "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345,
    "chr17": 83257441, "chr18": 80373285, "chr19": 58617616, "chr20": 64444167,
    "chr21": 46709983, "chr22": 50818468, "chrX": 156040895, "chrY": 57227415,
}

def expand_intervals_to_4mb(test_df):
    """Expand 1Mb intervals to 4Mb. Drop intervals that exceed chromosome boundary."""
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
            "diag_NA_rate": row["diag_NA_rate"]
        })
    
    if dropped > 0:
        print(f"Dropped {dropped} intervals exceeding chromosome boundary")
    return pd.DataFrame(expanded)

def predict_with_model(res_dir, test_df, model_name, devices=[0]):
    """Load model and run predictions on test dataset."""
    
    hparams = yaml.safe_load(open(os.path.join(res_dir, "lightning_logs/hparams.yaml"), "r"))
    print(f"\n=== Processing {model_name} ===")
    
    # Expand intervals to 4Mb, drop out-of-bound ones
    expanded_df = expand_intervals_to_4mb(test_df)
    valid_indices = expanded_df["original_idx"].values
    print(f"Valid intervals: {len(expanded_df)} / {len(test_df)}")
    
    # Dataset for prediction (4Mb windows)
    ds = epifold.data.dataset.ChromatinInteractionDataset(
        intervals=expanded_df[["chrom", "start", "end"]].reset_index(drop=True),
        input_sources=[
            SequenceFeatureSource(genome="hg38"),
            OrcaAuxFeatureSource(
                bed_file=os.path.expanduser("~/EpiFold/" + hparams["data_params"]["orca_aux_bed_file"]),
                features_file=os.path.expanduser("~/EpiFold/" + hparams["data_params"]["orca_aux_features_file"])
            )
        ],
        target_source=
            CoolFeatureSource(
                file_paths=[os.path.expanduser("~/EpiFold/" + cool) for cool in hparams["data_params"]["cool_files"]],
                resolution=hparams["data_params"]["resolution"],
                normalization="orca",
                orca_expected_npy=[os.path.expanduser("~/EpiFold/" + npy) for npy in hparams["data_params"]["orca_expected_npy"]],
            ),
    )
    
    # Dataset for targets (4Mb windows, 1000x1000)
    ds_targets = epifold.data.dataset.ChromatinInteractionDataset(
        intervals=expanded_df[["chrom", "start", "end"]].reset_index(drop=True),
        input_sources=[SequenceFeatureSource(genome="hg38")],
        target_source=
            CoolFeatureSource(
                file_paths=[os.path.expanduser("~/EpiFold/" + cool) for cool in hparams["data_params"]["cool_files"]],
                resolution=hparams["data_params"]["resolution"],
                normalization="orca",
                orca_expected_npy=[os.path.expanduser("~/EpiFold/" + npy) for npy in hparams["data_params"]["orca_expected_npy"]],
            ),
    )
    
    # Fetch targets
    from torch.utils.data import DataLoader
    loader = DataLoader(ds_targets, batch_size=16, shuffle=False, num_workers=min(8, os.cpu_count() or 1))
    _, t0 = ds_targets[0]
    n = len(ds_targets)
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
    pred = model.predict_on_dataset(ds, batch_size=4, devices=devices)
    
    print(f"Prediction shape: {pred.shape}")
    print(f"Target shape: {target.shape}")
    
    return pred, target, valid_indices

def main():
    test_df = pd.read_csv("intervals.csv")
    test_df = test_df[test_df["chrom"].isin(["chr9", "chr10"])]
    print(f"Test samples: {len(test_df)}")
    
    base_dir = os.path.expanduser("~/EpiFold")
    hff_res_dir = os.path.join(base_dir, "tmp/orca/EpiFold_HFF_aux_model_4M")
    h1esc_res_dir = os.path.join(base_dir, "tmp/orca/EpiFold_H1ESC_aux_model_4M")
    
    hff_pred, hff_target, hff_valid_idx = predict_with_model(hff_res_dir, test_df, "HFF_aux_4M", devices=[0])
    h1esc_pred, h1esc_target, h1esc_valid_idx = predict_with_model(h1esc_res_dir, test_df, "H1ESC_aux_4M", devices=[0])
    
    # Save results
    output_dir = "results/epifold_pred"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save 4M intervals (for the predictions)
    expanded_df = expand_intervals_to_4mb(test_df)
    
    print(f"\nSaving predictions to {output_dir}...")
    np.save(os.path.join(output_dir, "epifold_4m_hff_pred.npy"), hff_pred)
    np.save(os.path.join(output_dir, "epifold_4m_h1esc_pred.npy"), h1esc_pred)
    np.save(os.path.join(output_dir, "epifold_4m_hff_target.npy"), hff_target)
    np.save(os.path.join(output_dir, "epifold_4m_h1esc_target.npy"), h1esc_target)
    # Save both 4M and 1M intervals
    expanded_df.to_csv(os.path.join(output_dir, "intervals_4m.csv"), index=False)
    test_df.loc[hff_valid_idx].reset_index(drop=True).to_csv(os.path.join(output_dir, "intervals_1m.csv"), index=False)
    
    print(f"HFF pred shape: {hff_pred.shape}")
    print(f"H1ESC pred shape: {h1esc_pred.shape}")
    print("Done!")

if __name__ == "__main__":
    main()
