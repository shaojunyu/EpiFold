#!/usr/bin/env python3
"""Context-jitter ensemble for the chr14-first SJALL068279 derivative."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from epifold.data.sources import BigWigFeatureSource, SequenceFeatureSource
from epifold.lighting import EpiFoldLightning
from predict_sjall068279_sv import (
    DEFAULT_BP6,
    DEFAULT_BP14,
    block_metrics,
    build_experimental_matrix,
    plot_triangle_comparison,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cool_file", required=True)
    parser.add_argument("--bw_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--junction_offsets_mb", default="1.5,1.75,2,2.25,2.5")
    parser.add_argument("--common_half_width_mb", type=float, default=1.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prediction_label", default="context ensemble")
    parser.add_argument("--rc_ensemble", action="store_true")
    return parser.parse_args()


def build_input(bw_file: str, left_bp: int, window_bp: int = 4_000_000):
    right_bp = window_bp - left_bp
    pieces = (
        ("chr14", DEFAULT_BP14 - left_bp, DEFAULT_BP14, False),
        ("chr6", DEFAULT_BP6 - right_bp, DEFAULT_BP6, True),
    )
    sequence = SequenceFeatureSource(genome="hg38")
    signal = BigWigFeatureSource(bw_file, transforms="log")
    seq = np.concatenate(
        [sequence.fetch(chrom, start, end, rc=rc) for chrom, start, end, rc in pieces],
        axis=-1,
    ).astype(np.float32)
    sig = np.concatenate(
        [signal.fetch(chrom, start, end, rc=rc) for chrom, start, end, rc in pieces],
        axis=-1,
    ).astype(np.float32)
    return np.concatenate((seq, sig), axis=0)


@torch.inference_mode()
def run_model(model, inputs, device, rc_ensemble=False):
    value = torch.from_numpy(inputs).unsqueeze(0).to(device)

    def forward(x):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(x)
        return output[0] if isinstance(output, tuple) else output

    prediction = forward(value).float()
    if rc_ensemble:
        order = torch.tensor([3, 2, 1, 0, 4], device=device)
        rc_value = value.index_select(1, order).flip(-1)
        prediction = (prediction + forward(rc_value).flip((-1, -2)).float()) / 2
    return prediction[0, 0].cpu().numpy().astype(np.float32)


def main():
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    resolution = 5_000
    window_bp = 4_000_000
    common_bp = int(round(args.common_half_width_mb * 1_000_000))
    offsets = [int(round(float(x) * 1_000_000)) for x in args.junction_offsets_mb.split(",")]
    if any(x % resolution for x in offsets + [common_bp]):
        raise ValueError("offsets and common width must be 5-kb aligned")
    if any(x < common_bp or window_bp - x < common_bp for x in offsets):
        raise ValueError("every context must cover the requested common interval")

    device = torch.device(args.device)
    model = EpiFoldLightning.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.to(device).eval().freeze()
    predictions = []
    for left_bp in offsets:
        inputs = build_input(args.bw_file, left_bp, window_bp)
        full = run_model(model, inputs, device, rc_ensemble=args.rc_ensemble)
        start = (left_bp - common_bp) // resolution
        end = (left_bp + common_bp) // resolution
        predictions.append(full[start:end, start:end])
        print(f"finished context left={left_bp / 1e6:.3f} Mb", flush=True)
    stack = np.stack(predictions)

    observed_raw, _ = build_experimental_matrix(
        args.cool_file,
        DEFAULT_BP6,
        DEFAULT_BP14,
        window_bp,
        resolution,
        chr14_first=True,
    )
    center = observed_raw.shape[0] // 2
    half_bins = common_bp // resolution
    observed_log = np.log2(
        observed_raw[center - half_bins : center + half_bins, center - half_bins : center + half_bins]
        + 1
    ).astype(np.float32)

    aggregates = {
        "mean": stack.mean(axis=0),
        "median": np.median(stack, axis=0),
        "q25": np.quantile(stack, 0.25, axis=0).astype(np.float32),
    }
    metrics = {}
    for name, prediction in aggregates.items():
        np.savez_compressed(
            output / f"context_{name}.npz",
            experimental_log2=observed_log,
            prediction_log2=prediction,
            context_predictions=stack,
            junction_offsets_bp=np.asarray(offsets),
        )
        plot_triangle_comparison(
            output / f"context_{name}_triangle.png",
            observed_log,
            prediction,
            -args.common_half_width_mb,
            args.common_half_width_mb,
            prediction_vmax=4.0,
            annotate_hijacking=True,
            chr14_first=True,
            prediction_label=f"{args.prediction_label} ({name})",
        )
        metrics[name] = block_metrics(observed_log, prediction)
    with (output / "metrics.json").open("w") as handle:
        json.dump(
            {
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "junction_offsets_bp": offsets,
                "common_half_width_bp": common_bp,
                "rc_ensemble": args.rc_ensemble,
                "aggregates": metrics,
            },
            handle,
            indent=2,
        )
    print(f"Wrote context ensemble to {output}", flush=True)


if __name__ == "__main__":
    main()
