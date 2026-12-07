"""Compare predictions from deposited genome-wide tracks with the manuscript arrays."""

import argparse
import json
from pathlib import Path

import numpy as np

from epifold.inference import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing catalog.json")
    parser.add_argument("models", nargs="*", help="Model names (default: entire catalog)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    catalog = json.loads((args.data_dir / "catalog.json").read_text())
    for name in args.models or catalog:
        entry = catalog[name]
        model = Predictor.from_release(args.data_dir, name, args.device)
        result = model.predict_region(*entry["region"])
        reference = np.load(args.data_dir / entry["reference"], allow_pickle=False)
        bins = reference.shape[-1]
        difference = result.shape[-1] - bins
        if difference < 0 or difference % 2:
            raise ValueError(f"{name}: benchmark grid does not align with model output")
        start = difference // 2
        center = result[:, start:start + bins, start:start + bins]
        if center.shape != reference.shape:
            raise ValueError(f"{name}: expected {reference.shape}, got {center.shape}")
        correlations = [
            np.corrcoef(pred.ravel(), ref.ravel())[0, 1]
            for pred, ref in zip(center, reference)
        ]
        print(name, result.shape, "Pearson", *correlations, flush=True)
        if not all(r > 0.99 for r in correlations):
            raise ValueError(f"{name}: prediction differs from archived reference")
        del model, result, center


if __name__ == "__main__":
    main()
