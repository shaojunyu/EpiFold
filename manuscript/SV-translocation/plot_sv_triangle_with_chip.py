#!/usr/bin/env python3
"""Add the exact model-input H3K27ac track below an existing SV triangle."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BP6 = 156_489_324
BP14 = 99_619_702
ARID1B_ENHANCER = (156_155_000, 156_165_000)
BCL11B = (99_169_287, 99_272_197)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_npz", required=True)
    parser.add_argument("--output", required=True, help="Output PDF path")
    parser.add_argument("--prediction_vmax", type=float, default=4.0)
    parser.add_argument("--prediction_label", default="Original EpiFold prediction")
    parser.add_argument("--resolution", type=int, default=5_000)
    parser.add_argument(
        "--track_space",
        choices=("raw", "model"),
        default="raw",
        help="Show raw coverage like Fig. 3D or the log-transformed model channel.",
    )
    parser.add_argument(
        "--track_vmax",
        type=float,
        default=300.0,
        help="Track y maximum; Fig. 3D uses 0--300 for the leukemia reference view.",
    )
    parser.add_argument(
        "--paper_orientation",
        action="store_true",
        help="Reverse the derivative display to chr14-first, matching Fig. 3D bottom.",
    )
    return parser.parse_args()


def triangle_mesh(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(-1, 1, n + 1)
    x_mesh = (edges[:, None] + edges[None, :]) / 2
    y_mesh = (edges[None, :] - edges[:, None]) / 2
    lower_mask = np.tril(np.ones((n, n), dtype=bool), k=-1)
    return x_mesh, y_mesh, lower_mask


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.input_npz) as data:
        observed = data["experimental_log2"].astype(np.float32)
        predicted = data["prediction_log2"].astype(np.float32)
        model_input = data["derivative_input"].astype(np.float32)

    if observed.shape != (800, 800) or model_input.shape != (5, 4_000_000):
        raise ValueError("Expected the original 4-Mb/5-kb prediction archive")
    if args.resolution != 5_000:
        raise ValueError("This saved model input was predicted at 5-kb resolution")

    # The displayed 2-Mb window is output bins 200:600 and input bases 1--3 Mb.
    start_bin, end_bin = 200, 600
    observed = observed[start_bin:end_bin, start_bin:end_bin]
    predicted = predicted[start_bin:end_bin, start_bin:end_bin]
    chip_per_base = model_input[4]
    if args.track_space == "raw":
        # BigWigFeatureSource uses ln(raw + 1); inversion is exact apart from
        # float32 rounding and makes the track comparable to Fig. 3D.
        chip_per_base = np.expm1(chip_per_base)
    chip_per_bin = chip_per_base.reshape(-1, args.resolution).mean(axis=1)
    chip = chip_per_bin[start_bin:end_bin]
    if args.paper_orientation:
        observed = observed[::-1, ::-1]
        predicted = predicted[::-1, ::-1]
        chip = chip[::-1]
    centers = np.linspace(-1 + args.resolution / 2e6, 1 - args.resolution / 2e6, chip.size)

    x_mesh, y_mesh, lower_mask = triangle_mesh(observed.shape[0])
    fig = plt.figure(figsize=(14.2, 6.7), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(5.0, 1.15))
    triangle_axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    track_axes = [fig.add_subplot(grid[1, i]) for i in range(2)]

    nonzero = observed[observed > 0]
    observed_vmax = float(np.percentile(nonzero, 99.5)) if nonzero.size else 1.0
    for index, (axis, matrix, title, vmax) in enumerate(
        (
            (triangle_axes[0], observed, "Experimental H3K27ac HiChIP", observed_vmax),
            (triangle_axes[1], predicted, args.prediction_label, args.prediction_vmax),
        )
    ):
        mesh = axis.pcolormesh(
            x_mesh,
            y_mesh,
            np.ma.array(matrix, mask=lower_mask),
            cmap="Reds",
            vmin=0,
            vmax=vmax,
            shading="flat",
            rasterized=True,
        )
        axis.axvline(0, color="#D89000", linestyle="--", linewidth=1.0)
        axis.set(xlim=(-1, 1), ylim=(0, 1), aspect="equal")
        axis.set_title(f"{title}\n(independent scale: 0–{vmax:.2f})")
        axis.set_ylabel("half contact separation (Mb)")
        axis.tick_params(axis="x", labelbottom=False)
        fig.colorbar(mesh, ax=axis, shrink=0.76, label="log2(contact count + 1)")

        track = track_axes[index]
        track.fill_between(centers, chip, color="#1464A0", alpha=0.88, linewidth=0)
        track.plot(centers, chip, color="#0A416B", linewidth=0.45)
        track.axvline(0, color="#D89000", linestyle="--", linewidth=1.0)
        track.set_xlim(-1, 1)
        if args.track_space == "raw":
            track.set_ylim(0, args.track_vmax)
        else:
            track.set_ylim(0, max(float(np.percentile(chip, 99.8)) * 1.12, 1e-3))
        track.set_xlabel("derivative coordinate relative to junction (Mb)")
        track.set_ylabel(
            "H3K27ac HiChIP\nraw coverage"
            if args.track_space == "raw"
            else "model-input\nln(H3K27ac + 1)"
        )
        track.spines[["top", "right"]].set_visible(False)

    # Original orientation: chr6-left(+) | reverse(chr14-left).
    enhancer = np.array((
        (ARID1B_ENHANCER[0] - BP6) / 1e6,
        (ARID1B_ENHANCER[1] - BP6) / 1e6,
    ))
    bcl11b = np.array((
        (BP14 - BCL11B[1]) / 1e6,
        (BP14 - BCL11B[0]) / 1e6,
    ))
    if args.paper_orientation:
        enhancer = -enhancer[::-1]
        bcl11b = -bcl11b[::-1]
    for track in track_axes:
        track.axvspan(*enhancer, color="#00A6D6", alpha=0.35)
        track.axvspan(*bcl11b, color="#663399", alpha=0.20)
        ymax = track.get_ylim()[1]
        track.text(np.mean(enhancer), ymax * 0.96, "ARID1B enhancer", color="#0057B8", fontsize=8, ha="center", va="top")
        track.text(np.mean(bcl11b), ymax * 0.96, "BCL11B", color="#663399", fontsize=8, ha="center", va="top")
        left_label, right_label = (
            ("chr14-derived", "chr6-derived")
            if args.paper_orientation
            else ("chr6-left (+)", "reverse(chr14-left)")
        )
        track.text(-0.98, ymax * 0.08, left_label, fontsize=8, ha="left")
        track.text(0.98, ymax * 0.08, right_label, fontsize=8, ha="right")

    orientation = (
        "paper-aligned: chr14-derived | chr6-derived"
        if args.paper_orientation
        else "original: chr6-left | reverse(chr14-left)"
    )
    track_description = (
        f"raw H3K27ac HiChIP coverage (fixed 0–{args.track_vmax:g}, comparable to Fig. 3D)"
        if args.track_space == "raw"
        else "exact ln(H3K27ac + 1) channel supplied to EpiFold"
    )
    fig.suptitle(
        f"SJALL068279 derivative input | {orientation}\nBlue track: {track_description}",
        fontsize=13,
        y=0.985,
    )
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".png"), dpi=220)
    plt.close(fig)
    print(f"Wrote {output}")
    print(f"Wrote {output.with_suffix('.png')}")


if __name__ == "__main__":
    main()
