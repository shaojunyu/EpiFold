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

# Setup paths
ROOT = next(
    p
    for p in [Path(__file__).resolve(), *Path(__file__).resolve().parents]
    if (p / "src" / "epifold").exists()
)
sys.path.insert(0, str(ROOT / "src"))

import epifold.lighting
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import (
    SequenceFeatureSource,
    BigWigFeatureSource,
    CoolFeatureSource,
)

TMP_HICHIP = ROOT / "tmp" / "HiChIP"
METADATA_CSV = ROOT / "manuscript" / "HiChIP" / "HiChIP_data_metadata.csv"

# Requested Target Directory
TARGET_BASE = Path("/projects/b1042/bme4234/epifold/whole_genome_pred")
PRED_DIR = TARGET_BASE / "predictions"
CONSENSUS_CSV = TARGET_BASE / "consensus_whole_genome_2Mb_5kb.csv"

PRED_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 4
NUM_WORKERS = 8
DEVICES = [0]


def parse_run(run_name: str):
    for mode in ("seq_chip", "seq_only"):
        for mark in ("H3K27ac", "H3K27me3"):
            suffix = f"_{mark}_5k_2MB_{mode}"
            if run_name.endswith(suffix):
                return run_name[: -len(suffix)], mark, mode
    return None, None, None


def best_ckpt(ckpt_dir: Path):
    def parse(c):
        try:
            parts = dict(kv.split("=") for kv in c.stem.split("-"))
            return {
                "best_ckpt": str(c),
                "val_pearson": float(parts["val_pearson"]),
            }
        except (KeyError, ValueError):
            return None

    candidates = [parse(c) for c in ckpt_dir.glob("*.ckpt")]
    return max(
        (c for c in candidates if c), key=lambda x: x["val_pearson"], default=None
    )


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
    parser = argparse.ArgumentParser(description="Run whole genome predictions.")
    parser.add_argument(
        "--run_name",
        type=str,
        help="Specific run name to predict (e.g., K562_H3K27ac_5k_2MB_seq_chip). If omitted, processes all.",
        default=None,
    )
    parser.add_argument(
        "--skip_targets",
        action="store_true",
        help="Skip saving true cool targets (saves memory/time)",
    )
    args = parser.parse_args()

    metadata_df = pd.read_csv(METADATA_CSV)
    valid_pairs = set(zip(metadata_df["cell_type"], metadata_df["histone_mark"]))

    runs_to_process = []

    if args.run_name:
        run_dirs = [TMP_HICHIP / args.run_name]
    else:
        run_dirs = sorted(TMP_HICHIP.iterdir())

    for run_dir in run_dirs:
        if not run_dir.is_dir():
            continue

        sample, mark, mode = parse_run(run_dir.name)
        if sample is None or (sample, mark) not in valid_pairs:
            continue

        ckpt = best_ckpt(run_dir / "lightning_logs" / "checkpoints")
        hparams_yaml = run_dir / "lightning_logs" / "hparams.yaml"

        if ckpt is None or not hparams_yaml.exists():
            print(f"[Warning] Missing ckpt or hparams for {run_dir.name}")
            continue

        runs_to_process.append(
            {
                "run_name": run_dir.name,
                "sample": sample,
                "mark": mark,
                "mode": mode,
                "hparams_yaml": str(hparams_yaml),
                "best_ckpt": ckpt["best_ckpt"],
            }
        )

    print(f"Found {len(runs_to_process)} valid runs to process.")

    if not CONSENSUS_CSV.exists():
        raise FileNotFoundError(
            f"Consensus CSV not found at {CONSENSUS_CSV}. Please copy it first."
        )

    # Load consensus intervals
    intervals_df = pd.read_csv(CONSENSUS_CSV)
    print(f"Loaded {len(intervals_df)} consensus intervals.")

    for r in tqdm(runs_to_process, desc="Runs"):
        out_path = PRED_DIR / f"{r['run_name']}.npz"
        if out_path.exists():
            print(f"\n[skip] {r['run_name']} (already exists)")
            continue

        with open(r["hparams_yaml"]) as f:
            hparams = yaml.safe_load(f)

        print(f"\nProcessing {r['run_name']}...")

        # 1. Build Dataset
        t0 = time.perf_counter()
        ds = build_dataset(hparams, intervals_df)
        print(f"  [dataset built] {time.perf_counter() - t0:.1f}s")

        # 2. Predict
        t0 = time.perf_counter()
        model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(r["best_ckpt"])
        preds = model.predict_on_dataset(
            ds, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, devices=DEVICES
        )
        print(f"  [predict]       {time.perf_counter() - t0:.1f}s")

        # 3. Load Targets (Optional)
        targets = None
        if not args.skip_targets:
            t0 = time.perf_counter()
            target_loader = DataLoader(
                _TargetOnlyDataset(ds),
                batch_size=BATCH_SIZE,
                num_workers=NUM_WORKERS,
                shuffle=False,
            )
            # Use float16 for targets to save disk space
            targets = np.concatenate(
                [y.numpy().astype(np.float16) for y in target_loader], axis=0
            )
            print(f"  [targets]       {time.perf_counter() - t0:.1f}s")

        # 4. Save
        t0 = time.perf_counter()
        # Convert preds to float16 to save space
        preds = preds.astype(np.float16)

        if targets is not None:
            np.savez_compressed(out_path, preds=preds, targets=targets)
        else:
            np.savez_compressed(out_path, preds=preds)

        print(f"  [saved]         {time.perf_counter() - t0:.1f}s to {out_path.name}")


if __name__ == "__main__":
    main()
