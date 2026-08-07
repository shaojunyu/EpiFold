"""Predict a trained EpiFold model on prepared Akita benchmark intervals."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import (
    BigWigFeatureSource,
    CoolFeatureSource,
    SequenceFeatureSource,
)
from epifold.lighting import EpiFoldLightning

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--intervals", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--devices", default="0", help="Comma-separated GPU IDs or 'cpu'.")
    return parser.parse_args()


def resolve_path(path: str) -> str:
    candidate = Path(path)
    return str(candidate if candidate.is_absolute() else PROJECT_ROOT / candidate)


def find_best_checkpoint(model_dir: Path) -> Path:
    checkpoints = list((model_dir / "lightning_logs/checkpoints").glob("*.ckpt"))
    scored = []
    for checkpoint in checkpoints:
        match = re.search(r"val_loss=([0-9.eE+-]+)", checkpoint.name)
        if match:
            scored.append((float(match.group(1).rstrip("-")), checkpoint))
    if not scored:
        raise FileNotFoundError(f"No val_loss checkpoint found under {model_dir}.")
    return min(scored)[1]


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint or find_best_checkpoint(args.model_dir)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    data_params = checkpoint_data["hyper_parameters"]["data_params"]

    intervals = pd.read_csv(args.intervals)
    intervals = intervals.loc[intervals["split"] == "test"].reset_index(drop=True)
    if intervals.empty:
        raise ValueError(f"No test intervals found in {args.intervals}.")

    input_sources = [SequenceFeatureSource(genome=data_params.get("genome", "hg38"))]
    if data_params.get("bw_files"):
        input_sources.append(
            BigWigFeatureSource(
                [resolve_path(path) for path in data_params["bw_files"]],
                transforms=data_params.get("bw_transforms"),
            )
        )
    target_source = CoolFeatureSource(
        [resolve_path(path) for path in data_params["cool_files"]],
        resolution=data_params["resolution"],
        normalization=data_params["target_normalization"],
        crop_size=data_params.get("target_crop_size", 0),
        akita_clip=data_params.get("akita_clip", 2.0),
    )
    dataset = ChromatinInteractionDataset(
        intervals=intervals[["chrom", "start", "end"]].copy(),
        input_sources=input_sources,
        target_source=target_source,
    )
    dataset.prediction_mode = True

    model = EpiFoldLightning.load_from_checkpoint(checkpoint)
    model.eval()
    devices = "cpu" if args.devices == "cpu" else [int(x) for x in args.devices.split(",")]
    predictions = model.predict_on_dataset(
        dataset, devices=devices, batch_size=args.batch_size
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.output_dir / "pred.npy", predictions)
    intervals.to_csv(args.output_dir / "regions.csv", index=False)
    (args.output_dir / "checkpoint.txt").write_text(f"{checkpoint.resolve()}\n")
    print(f"Saved {predictions.shape} predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
