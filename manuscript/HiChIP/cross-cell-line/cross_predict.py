import argparse
import os
import sys
import time
import yaml
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset as TorchDataset
from joblib import Parallel, delayed

# Setup paths
ROOT = next(
    p
    for p in [Path(__file__).resolve(), *Path(__file__).resolve().parents]
    if (p / "src" / "epifold").exists()
)
sys.path.insert(0, str(ROOT / "src"))

import epifold.metrics
import epifold.lighting
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import (
    SequenceFeatureSource,
    BigWigFeatureSource,
    CoolFeatureSource,
)

TMP_HICHIP = ROOT / "tmp" / "HiChIP"
PROCESSED_DIR = ROOT / "manuscript" / "data" / "processed"
OUT_DIR = ROOT / "manuscript" / "HiChIP" / "cross-cell-line" / "results"

BATCH_SIZE = 16
NUM_WORKERS = 8
DEVICES = [0]
N_JOBS_SCC = 16
TEST_CHROMS = ["chr11", "chr12"]


def best_ckpt(ckpt_dir: Path):
    def parse(c):
        try:
            parts = dict(kv.split("=") for kv in c.stem.split("-"))
            return {
                "best_ckpt": str(c),
                "val_pearson": float(parts.get("val_pearson", 0)),
                "val_loss": float(parts.get("val_loss", 0)),
            }
        except (KeyError, ValueError):
            return None

    candidates = [parse(c) for c in ckpt_dir.glob("*.ckpt")]
    # return max(
    #     (c for c in candidates if c), key=lambda x: x["val_pearson"], default=None
    # )
    return min((c for c in candidates if c), key=lambda x: x["val_loss"], default=None)


def build_dataset(hparams: dict, intervals_df: pd.DataFrame):
    dp = hparams["data_params"]
    sources = [SequenceFeatureSource(genome=dp["genome"])]
    if dp.get("bw_files"):
        sources.append(
            BigWigFeatureSource(
                [str(ROOT / p) for p in dp["bw_files"]],
                transforms=dp.get("bw_transforms"),
            )
        )
    target = CoolFeatureSource(
        [str(ROOT / p) for p in dp["cool_files"]],
        resolution=dp["resolution"],
        normalization=dp["target_normalization"],
        crop_size=dp["target_crop_size"],
    )
    return ChromatinInteractionDataset(
        intervals=intervals_df, input_sources=sources, target_source=target
    )


class _TargetOnlyDataset(TorchDataset):
    def __init__(self, src_ds: ChromatinInteractionDataset):
        self._ds = src_ds

    def __len__(self):
        return len(self._ds)

    def __getitem__(self, idx):
        interval = self._ds.intervals.iloc[idx]
        chrom = str(interval.chrom)
        cool_chrom = self._ds._to_cool_chrom(chrom)
        start, end = int(interval.start), int(interval.end)
        return self._ds._fetch_target(cool_chrom, start, end, apply_rc=False)


def main():
    parser = argparse.ArgumentParser(description="Cross cell-line HiChIP prediction.")
    parser.add_argument(
        "--model_sample", type=str, required=True, help="Cell line A (model)"
    )
    parser.add_argument(
        "--data_sample", type=str, required=True, help="Cell line B (data)"
    )
    parser.add_argument(
        "--mark", type=str, default="H3K27ac", help="Histone mark (e.g. H3K27ac)"
    )
    parser.add_argument(
        "--mode", type=str, default="seq_chip", help="Input mode (seq_chip or seq_only)"
    )
    parser.add_argument(
        "--skip_targets", action="store_true", help="Skip saving true targets"
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_prefix = (
        f"model_{args.model_sample}_data_{args.data_sample}_{args.mark}_{args.mode}"
    )
    out_npz = OUT_DIR / f"{out_prefix}.npz"
    out_csv = OUT_DIR / f"{out_prefix}_scc.csv"

    if out_npz.exists():
        print(f"[skip] {out_npz.name} already exists.")
        return

    # Paths for Model A
    model_run_name = f"{args.model_sample}_{args.mark}_5k_2MB_{args.mode}"
    model_run_dir = TMP_HICHIP / model_run_name
    ckpt_info = best_ckpt(model_run_dir / "lightning_logs" / "checkpoints")
    if not ckpt_info:
        raise FileNotFoundError(f"Could not find checkpoint for {model_run_name}")
    print(f"Loaded Model A from: {ckpt_info['best_ckpt']}")

    # Paths for Data B
    data_run_name = f"{args.data_sample}_{args.mark}_5k_2MB_{args.mode}"
    data_run_dir = TMP_HICHIP / data_run_name
    data_hparams_yaml = data_run_dir / "lightning_logs" / "hparams.yaml"
    if not data_hparams_yaml.exists():
        raise FileNotFoundError(
            f"Could not find hparams for {data_run_name} at {data_hparams_yaml}"
        )

    intervals_csv = (
        PROCESSED_DIR
        / f"{args.data_sample}_HiChIP_{args.mark}_2Mb_5kb"
        / "intervals.csv"
    )
    if not intervals_csv.exists():
        raise FileNotFoundError(
            f"Could not find intervals CSV for Data B: {intervals_csv}"
        )

    intervals_df = pd.read_csv(intervals_csv)
    intervals_df = intervals_df[intervals_df["chrom"].isin(TEST_CHROMS)].reset_index(
        drop=True
    )
    if intervals_df.empty:
        raise ValueError("No test intervals found.")

    with open(data_hparams_yaml) as f:
        data_hparams = yaml.safe_load(f)

    # 1. Build Dataset with Data B
    t0 = time.perf_counter()
    ds = build_dataset(data_hparams, intervals_df)
    print(
        f"Dataset built with Data B ({args.data_sample}) in {time.perf_counter() - t0:.1f}s"
    )

    # 2. Predict with Model A
    t0 = time.perf_counter()
    model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(
        ckpt_info["best_ckpt"]
    )
    preds = model.predict_on_dataset(
        ds, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, devices=DEVICES
    )
    print(
        f"Prediction with Model A ({args.model_sample}) completed in {time.perf_counter() - t0:.1f}s"
    )

    # 3. Load Targets (from Data B)
    targets = None
    if not args.skip_targets:
        t0 = time.perf_counter()
        target_loader = DataLoader(
            _TargetOnlyDataset(ds),
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            shuffle=False,
        )
        targets = np.concatenate(
            [y.numpy().astype(np.float16) for y in target_loader], axis=0
        )
        print(f"Loaded targets from Data B in {time.perf_counter() - t0:.1f}s")

    # 4. Save NPZ
    preds_f16 = preds.astype(np.float16)
    if targets is not None:
        np.savez_compressed(out_npz, preds=preds_f16, targets=targets)
    else:
        np.savez_compressed(out_npz, preds=preds_f16)
    print(f"Saved predictions to {out_npz}")

    # 5. Compute SCC
    if targets is not None:
        print("Computing SCC...")

        def calc_scc(i):
            tgt_m = targets[i].mean(axis=0)
            pred_m = preds_f16[i].mean(axis=0)
            return epifold.metrics.calculate_scc(np.exp2(tgt_m), np.exp2(pred_m))

        scc_vals = Parallel(n_jobs=N_JOBS_SCC)(
            delayed(calc_scc)(i) for i in tqdm(range(len(targets)))
        )

        out_df = intervals_df.copy()
        out_df["SCC"] = scc_vals
        out_df.to_csv(out_csv, index=False)
        print(f"Saved SCC metrics to {out_csv}")
        print(f"Mean SCC: {np.mean(scc_vals):.4f}")


if __name__ == "__main__":
    main()
