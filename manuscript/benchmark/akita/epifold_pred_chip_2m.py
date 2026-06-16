"""Predict EpiFold 2M ChIP models on test regions.

Regions are selected from the Akita test set, expanded to 2M, and filtered
by chromosome boundaries. Both HFF and H1ESC models are run by default.

Prediction output per model: pred.npy, target.npy, regions.csv
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import glob
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = "/gpfs/projects/p32700/EpiFold"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import epifold.lighting
from epifold.model.models import EpiFoldModel
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import SequenceFeatureSource, BigWigFeatureSource, CoolFeatureSource

CHROM_SIZES = {"chr11": 135_086_622, "chr12": 133_275_309}
RES_1M = 1_048_576
RES_2M = 2_048_000
HALF_EXPAND = (RES_2M - RES_1M) // 2  # 524288


def select_regions(akita_regions, n=1000, seed=42):
    """Randomly sample N regions, expand to 2M, filter by chromosome bounds."""
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(akita_regions), size=n, replace=False)
    selected = akita_regions.iloc[indices].copy()
    selected["start_2m"] = selected["start"] - HALF_EXPAND
    selected["end_2m"] = selected["stop"] + HALF_EXPAND

    valid = (selected["start_2m"] >= 0) & \
            selected.apply(lambda r: r["end_2m"] <= CHROM_SIZES[r["chr"]], axis=1)
    selected = selected[valid].reset_index(drop=True)
    print(f"Selected {n} -> {len(selected)} valid after 2M expansion")
    return selected


def load_best_checkpoint(model_dir):
    checkpoints = glob.glob(f"{model_dir}/lightning_logs/checkpoints/epoch*.ckpt")
    best = max(checkpoints, key=lambda p: float(p.split("val_pearson=")[1].split(".ckpt")[0]))
    print(f"Loading: {best}")

    ckpt = torch.load(best, map_location="cpu", weights_only=False)
    hp = ckpt["hyper_parameters"]

    model = EpiFoldModel(**hp["model_params"])

    state_dict = ckpt["state_dict"]
    clean_state_dict = {}
    for k, v in state_dict.items():
        new_key = k.replace("model.", "", 1) if k.startswith("model.") else k
        clean_state_dict[new_key] = v

    expected_size = clean_state_dict["rel_pos_emb.weight"].shape[0]
    if model.rel_pos_emb.weight.shape[0] != expected_size:
        model.max_rel_dist = expected_size
        model.rel_pos_emb = torch.nn.Embedding(expected_size, model.rel_pos_dim)

    missing, unexpected = model.load_state_dict(clean_state_dict, strict=False)
    print(f"  Loaded: {len(clean_state_dict)} keys, missing={len(missing)}, unexpected={len(unexpected)}")

    lightning_model = epifold.lighting.EpiFoldLightning(
        data_params=hp["data_params"],
        model_params=hp["model_params"],
        train_params=hp.get("train_params", {}),
        scheduler_params=hp.get("scheduler_params", {}),
    )
    lightning_model.model = model
    lightning_model.eval()
    return lightning_model, hp


def extract_targets_parallel(ds, num_workers=8):
    ds.prediction_mode = False
    loader = DataLoader(ds, batch_size=1, num_workers=num_workers, shuffle=False,
                        persistent_workers=(num_workers > 0))
    targets = []
    for batch in loader:
        _, tgt = batch
        if isinstance(tgt, tuple):
            tgt = tgt[0]
        targets.append(tgt.squeeze(0).numpy())
    return np.stack(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["H1ESC", "HFF", "all"], default="all")
    parser.add_argument("--n", type=int, default=1000, help="Number of test regions to sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=8)
    args = parser.parse_args()

    print(f"Sampling {args.n} regions from Akita test set (seed={args.seed})...")
    akita_regions_file = os.path.join(SCRIPT_DIR, "results/akita_pred/akita_test_regions.csv")
    akita_test_regions = pd.read_csv(akita_regions_file)
    selected = select_regions(akita_test_regions, n=args.n, seed=args.seed)

    # Build regions DataFrame in ChromatinInteractionDataset format
    regions_df = selected[["chr", "start_2m", "end_2m"]].copy()
    regions_df.columns = ["chrom", "start", "end"]

    chip_models = {
        "H1ESC": os.path.join(PROJECT_ROOT, "tmp/akita/EpiFold_H1ESC_seq_chip_2M"),
        "HFF": os.path.join(PROJECT_ROOT, "tmp/akita/EpiFold_HFF_seq_chip_2M"),
    }
    if args.model != "all":
        chip_models = {args.model: chip_models[args.model]}

    for name, model_dir in chip_models.items():
        print(f"\n{'='*50}")
        print(f"=== {name} chip model ===")
        lightning_model, hp = load_best_checkpoint(model_dir)
        config = hp["data_params"]

        output_dir = os.path.join(SCRIPT_DIR, f"results/epifold_{name}_chip_2m")
        os.makedirs(output_dir, exist_ok=True)

        bw_files = config.get("bw_files")
        if bw_files:
            bw_full = [os.path.join(PROJECT_ROOT, f) for f in bw_files]
            input_sources = [SequenceFeatureSource(genome="hg38"), BigWigFeatureSource(bw_full)]
        else:
            input_sources = [SequenceFeatureSource(genome="hg38")]

        cool_full = [os.path.join(PROJECT_ROOT, f) for f in config["cool_files"]]
        target_source = CoolFeatureSource(
            cool_full,
            resolution=config["resolution"],
            normalization=config["target_normalization"],
            crop_size=config.get("target_crop_size", 0)
        )

        ds = ChromatinInteractionDataset(
            intervals=regions_df,
            input_sources=input_sources,
            target_source=target_source,
        )

        print(f"Predicting {len(regions_df)} regions...")
        ds.prediction_mode = True
        preds = lightning_model.predict_on_dataset(ds, devices=[0], batch_size=2)
        print(f"Predictions shape: {preds.shape}")
        np.save(os.path.join(output_dir, "pred.npy"), preds)

        print(f"Extracting targets with {args.num_workers} workers...")
        targets = extract_targets_parallel(ds, num_workers=args.num_workers)
        print(f"Targets shape: {targets.shape}")
        np.save(os.path.join(output_dir, "target.npy"), targets)

        regions_df.to_csv(os.path.join(output_dir, "regions.csv"), index=False)
        selected[["chr", "start", "stop"]].to_csv(os.path.join(output_dir, "regions_1m.csv"), index=False)
        print(f"Saved to {output_dir}")

    print("\nDone.")


if __name__ == "__main__":
    main()
