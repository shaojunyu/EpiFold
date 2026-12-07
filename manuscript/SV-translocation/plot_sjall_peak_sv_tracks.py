#!/usr/bin/env python3
"""Plot an SJALL068279 SV triangle with raw H3K27ac and anchor tracks."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_npz", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prediction_vmax", type=float, default=4.0)
    parser.add_argument("--resolution", type=int, default=5_000)
    args = parser.parse_args()

    with np.load(args.input_npz) as data:
        observed = data["experimental_log2"].astype(np.float32)
        predicted = data["prediction_log2"].astype(np.float32)
        inputs = data["derivative_input"].astype(np.float32)
    if observed.shape != (800, 800) or inputs.shape != (6, 4_000_000):
        raise ValueError(
            f"Expected (800,800) matrices and a (6,4000000) input; got "
            f"{observed.shape} and {inputs.shape}"
        )

    start_bin, end_bin = 200, 600
    observed = observed[start_bin:end_bin, start_bin:end_bin]
    predicted = predicted[start_bin:end_bin, start_bin:end_bin]
    raw_chip = np.expm1(inputs[4]).reshape(800, args.resolution).mean(axis=1)
    anchors = inputs[5].reshape(800, args.resolution).max(axis=1)
    raw_chip = raw_chip[start_bin:end_bin]
    anchors = anchors[start_bin:end_bin]

    n = observed.shape[0]
    edges = np.linspace(-1, 1, n + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    x_mesh = (edges[:, None] + edges[None, :]) / 2
    y_mesh = (edges[None, :] - edges[:, None]) / 2
    mask = np.tril(np.ones((n, n), dtype=bool), -1)

    fig = plt.figure(figsize=(14.2, 7.5), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=(5.0, 1.15, 0.48))
    triangles = [fig.add_subplot(grid[0, i]) for i in range(2)]
    chip_axes = [fig.add_subplot(grid[1, i]) for i in range(2)]
    anchor_axes = [fig.add_subplot(grid[2, i]) for i in range(2)]

    obs_positive = observed[observed > 0]
    observed_vmax = float(np.percentile(obs_positive, 99.5))
    panels = (
        (triangles[0], observed, "Experimental H3K27ac HiChIP", observed_vmax),
        (triangles[1], predicted, "EpiFold + loop-anchor prediction", args.prediction_vmax),
    )
    for axis, matrix, title, vmax in panels:
        mesh = axis.pcolormesh(
            x_mesh, y_mesh, np.ma.array(matrix, mask=mask), cmap="Reds",
            vmin=0, vmax=vmax, shading="flat", rasterized=True,
        )
        axis.axvline(0, color="#D89000", linestyle="--", linewidth=1)
        axis.set(xlim=(-1, 1), ylim=(0, 1), aspect="equal")
        axis.set_title(f"{title}\n(independent scale: 0–{vmax:.2f})")
        axis.set_ylabel("half contact separation (Mb)")
        axis.tick_params(axis="x", labelbottom=False)
        fig.colorbar(mesh, ax=axis, shrink=0.74, label="log2(contact count + 1)")

    chip_vmax = max(float(np.percentile(raw_chip, 99.8)) * 1.10, 1.0)
    for chip_axis, anchor_axis in zip(chip_axes, anchor_axes):
        chip_axis.fill_between(centers, raw_chip, color="#1464A0", alpha=0.88, linewidth=0)
        chip_axis.plot(centers, raw_chip, color="#0A416B", linewidth=0.4)
        chip_axis.axvline(0, color="#D89000", linestyle="--", linewidth=1)
        chip_axis.set(xlim=(-1, 1), ylim=(0, chip_vmax), ylabel="H3K27ac\nraw coverage")
        chip_axis.tick_params(axis="x", labelbottom=False)
        chip_axis.spines[["top", "right"]].set_visible(False)
        chip_axis.text(-0.98, chip_vmax * 0.91, "chr14 (+)", ha="left", va="top", fontsize=8)
        chip_axis.text(0.98, chip_vmax * 0.91, "chr6 (-)", ha="right", va="top", fontsize=8)

        anchor_axis.fill_between(centers, 0, anchors, step="mid", color="#E69F00", alpha=0.9)
        anchor_axis.axvline(0, color="#D89000", linestyle="--", linewidth=1)
        anchor_axis.set(
            xlim=(-1, 1), ylim=(0, 1.05), yticks=(0, 1),
            xlabel="derivative coordinate relative to junction (Mb)",
            ylabel="loop\nanchor",
        )
        anchor_axis.spines[["top", "right"]].set_visible(False)

    fig.suptitle("SJALL068279 BCL11B--ARID1B enhancer derivative | chr14-first, forward-only")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Wrote {output}")
    print(f"Wrote {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
