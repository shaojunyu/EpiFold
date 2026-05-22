"""
HiChIP SCC Evaluation Summary
Run: python performance_summary.py

Phase 1 — predict: for each valid run, load model and save preds+targets to
              OUT_DIR/predictions/{run_name}.npz  (skipped if already exists)
Phase 2 — eval:    load .npz files, compute SCC in parallel, write CSVs
"""

from pathlib import Path
import sys, time, yaml
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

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
from torch.utils.data import DataLoader, Dataset as TorchDataset

TMP_HICHIP = ROOT / "tmp" / "HiChIP"
PROCESSED_DIR = ROOT / "manuscript" / "data" / "processed"
METADATA_CSV = ROOT / "manuscript" / "HiChIP" / "HiChIP_data_metadata.csv"
OUT_DIR = ROOT / "manuscript" / "results" / "HiChIP_summary"
PRED_DIR = OUT_DIR / "predictions"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 16
NUM_WORKERS = 8
DEVICES = [0]
N_JOBS_SCC = 16
TEST_CHROMS = ["chr11", "chr12"]

print(f"ROOT: {ROOT}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def parse_run(run_name: str):
    for mode in ("seq_chip", "seq_only"):
        for mark in ("H3K27ac", "H3K27me3"):
            suffix = f"_{mark}_5k_2MB_{mode}"
            if run_name.endswith(suffix):
                return run_name[: -len(suffix)], mark, mode
    return None


def best_ckpt(ckpt_dir: Path):
    def parse(c):
        try:
            parts = dict(kv.split("=") for kv in c.stem.split("-"))
            return {
                "best_ckpt": str(c),
                "val_epoch": int(parts["epoch"]),
                "val_step": int(parts["step"]),
                "val_loss": float(parts["val_loss"]),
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
    """Wraps a ChromatinInteractionDataset but only loads the target (no seq/BigWig)."""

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


def scc_from_npz(path: Path):
    d = np.load(path)
    n = len(d["preds"])
    gen = Parallel(n_jobs=N_JOBS_SCC, return_as="generator")(
        delayed(epifold.metrics.calculate_scc)(
            np.exp2(d["targets"][i].mean(0)), np.exp2(d["preds"][i].mean(0))
        )
        for i in range(n)
    )
    return list(tqdm(gen, total=n, desc="  scc", leave=False))


# ---------------------------------------------------------------------------
# Step 1: collect valid runs
# ---------------------------------------------------------------------------

metadata_df = pd.read_csv(METADATA_CSV)
valid_pairs = set(zip(metadata_df["cell_type"], metadata_df["histone_mark"]))

rows = []
for run_dir in sorted(TMP_HICHIP.iterdir()):
    parsed = parse_run(run_dir.name)
    if parsed is None:
        continue
    sample, mark, mode = parsed
    if (sample, mark) not in valid_pairs:
        continue

    ckpt = best_ckpt(run_dir / "lightning_logs" / "checkpoints")
    hparams_yaml = run_dir / "lightning_logs" / "hparams.yaml"
    intervals_csv = PROCESSED_DIR / f"{sample}_HiChIP_{mark}_2Mb_5kb" / "intervals.csv"

    if ckpt is None or not hparams_yaml.exists() or not intervals_csv.exists():
        continue

    rows.append(
        {
            "run_name": run_dir.name,
            "sample": sample,
            "mark": mark,
            "mode": mode,
            "hparams_yaml": str(hparams_yaml),
            "intervals_csv": str(intervals_csv),
            **ckpt,
        }
    )

runs_df = pd.DataFrame(rows)
print(f"Valid runs: {len(runs_df)}")
print(
    runs_df[["run_name", "sample", "mark", "mode", "val_pearson"]].to_string(
        index=False
    )
)
runs_df.to_csv(OUT_DIR / "runs_summary.csv", index=False)


# ---------------------------------------------------------------------------
# Step 2: predict and save .npz
# ---------------------------------------------------------------------------

for _, r in tqdm(runs_df.iterrows(), total=len(runs_df), desc="predict"):
    out = PRED_DIR / f"{r['run_name']}.npz"
    if out.exists():
        print(f"[skip] {r['run_name']}")
        continue

    intervals_df = pd.read_csv(r["intervals_csv"])
    intervals_df = intervals_df[intervals_df["chrom"].isin(TEST_CHROMS)].reset_index(
        drop=True
    )
    if intervals_df.empty:
        continue

    with open(r["hparams_yaml"]) as f:
        hparams = yaml.safe_load(f)

    t0 = time.perf_counter()
    ds = build_dataset(hparams, intervals_df)
    print(f"  [dataset]  {time.perf_counter() - t0:.1f}s  ({len(ds)} intervals)")

    t0 = time.perf_counter()
    preds = epifold.lighting.EpiFoldLightning.load_from_checkpoint(
        r["best_ckpt"]
    ).predict_on_dataset(
        ds, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, devices=DEVICES
    )
    print(f"  [predict]  {time.perf_counter() - t0:.1f}s")

    # collect targets via target-only dataset (skips sequence/BigWig loading)
    t0 = time.perf_counter()
    target_loader = DataLoader(
        _TargetOnlyDataset(ds),
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        shuffle=False,
    )
    targets = np.concatenate([y.numpy() for y in target_loader], axis=0)
    print(f"  [targets]  {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    np.savez(out, preds=preds, targets=targets)
    print(f"  [savez]    {time.perf_counter() - t0:.1f}s")
    print(f"[saved] {r['run_name']}")


# ---------------------------------------------------------------------------
# Step 3: compute SCC from saved .npz
# ---------------------------------------------------------------------------

rows = []
for _, r in tqdm(runs_df.iterrows(), total=len(runs_df), desc="eval "):
    npz = PRED_DIR / f"{r['run_name']}.npz"
    if not npz.exists():
        continue

    intervals_df = pd.read_csv(r["intervals_csv"])
    intervals_df = intervals_df[intervals_df["chrom"].isin(TEST_CHROMS)].reset_index(
        drop=True
    )

    scc_vals = scc_from_npz(npz)
    for i, s in enumerate(scc_vals):
        rows.append(
            {
                "run_name": r["run_name"],
                "sample": r["sample"],
                "mark": r["mark"],
                "mode": r["mode"],
                "chrom": intervals_df.iloc[i]["chrom"],
                "start": intervals_df.iloc[i]["start"],
                "end": intervals_df.iloc[i]["end"],
                "scc": s,
            }
        )

eval_df = pd.DataFrame(rows)
eval_df.to_csv(OUT_DIR / "hichip_scc_eval.csv", index=False)
print(
    f"Evaluated: {len(eval_df)} intervals across {eval_df['run_name'].nunique()} runs"
)
print(
    eval_df.groupby(["sample", "mark", "mode"])["scc"]
    .agg(["mean", "median", "std"])
    .to_string()
)


print(f"\nResults saved to {OUT_DIR}")
