#!/usr/bin/env python3
"""Publication-ready SJAUL068292 experimental-versus-predicted SV figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESOLUTION = 5_000
# Fig. 3E hg38 junction coordinates. Supplementary Table 3 lists the same
# junction in hg19 as chr14:99,922,115 and chr8:130,458,849.
BREAKPOINT14 = 99_604_887
BREAKPOINT8 = 129_966_283
BCL11B = (99_169_287, 99_272_197)
# Compact interval centered on the experimental BCL11B partner-profile peak.
BENC_REGION = (129_530_000, 129_590_000)


def display_interval(
    chrom: str,
    interval: tuple[int, int],
    half_span_mb: float,
    chr8_left_shift_mb: float = 0.0,
) -> tuple[float, float]:
    if chrom == "chr14":
        values = ((interval[0] - BREAKPOINT14) / 1e6,
                  (interval[1] - BREAKPOINT14) / 1e6)
    elif chrom == "chr8":
        # Display the derivative-minus chr8 segment in increasing reference
        # coordinates within the right half of the equal-width panel.
        window_start = BREAKPOINT8 - int(
            round((half_span_mb + chr8_left_shift_mb) * 1_000_000)
        )
        values = (
            (interval[0] - window_start) / 1e6,
            (interval[1] - window_start) / 1e6,
        )
    else:
        raise ValueError(chrom)
    return min(values), max(values)


def robust_vmax(matrix: np.ndarray) -> float:
    positive = matrix[matrix > 0]
    return float(np.percentile(positive, 99.5)) if positive.size else 1.0


def genomic_segment_labels(
    left_span_mb: float,
    right_span_mb: float,
    chr8_left_shift_mb: float = 0.0,
) -> tuple[str, str]:
    left_span = int(round(left_span_mb * 1_000_000))
    right_span = int(round(right_span_mb * 1_000_000))
    right_shift = int(round(chr8_left_shift_mb * 1_000_000))
    return (
        f"chr14 (+)\n{BREAKPOINT14 - left_span:,}–{BREAKPOINT14:,}",
        f"chr8 (+)\n"
        f"{BREAKPOINT8 - right_span - right_shift:,}–{BREAKPOINT8 - right_shift:,}",
    )


def triangle_mesh(
    view_start: float, view_end: float, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.linspace(view_start, view_end, n + 1)
    x = (edges[:, None] + edges[None, :]) / 2
    y = (edges[None, :] - edges[:, None]) / 2
    mask = np.tril(np.ones((n, n), dtype=bool), -1)
    return x, y, mask


def plot(
    input_npz: Path,
    output_stem: Path,
    zoom: bool,
    keep_track_orientation: bool = False,
    hide_anchor_track: bool = False,
    colorbar_right: bool = False,
    flip_chr8_cis_only: bool = False,
) -> None:
    with np.load(input_npz) as data:
        observed = data["experimental_log2"].astype(np.float32)
        predicted = data["prediction_log2"].astype(np.float32)
        inputs = data["derivative_input"].astype(np.float32)
    if observed.shape != (800, 800) or inputs.shape != (6, 4_000_000):
        raise ValueError(f"Unexpected arrays: {observed.shape}, {inputs.shape}")

    raw_chip = np.expm1(inputs[4]).reshape(800, RESOLUTION).mean(axis=1)
    anchors = inputs[5].reshape(800, RESOLUTION).max(axis=1)
    # Prediction is performed on the true chr14(+)/chr8(−) derivative. For
    # display only, reverse the chr8 half back into increasing reference
    # coordinates, matching the two-panel organization of Fig. 3E.
    permutation = np.concatenate((np.arange(400), np.arange(799, 399, -1)))
    if flip_chr8_cis_only:
        # Reorient only the chr8 cis block. Keep chr14-by-chr8 cross contacts
        # in their original locations so the SV contact domain is not moved.
        observed = observed.copy()
        predicted = predicted.copy()
        observed[400:, 400:] = observed[400:, 400:][::-1, ::-1]
        predicted[400:, 400:] = predicted[400:, 400:][::-1, ::-1]
    else:
        observed = observed[np.ix_(permutation, permutation)]
        predicted = predicted[np.ix_(permutation, permutation)]
    if not keep_track_orientation:
        raw_chip = raw_chip[permutation]
        anchors = anchors[permutation]
    if zoom:
        # One megabase from each chromosome, preserving a 50:50 split. Shift
        # the chr8 reference-coordinate window 100 kb toward lower positions.
        indices = np.concatenate((np.arange(200, 400), np.arange(580, 780)))
        extent = 1.0
        chr8_left_shift_mb = 0.1
    else:
        indices = np.arange(800)
        extent = 2.0
        chr8_left_shift_mb = 0.0
    observed = observed[np.ix_(indices, indices)]
    predicted = predicted[np.ix_(indices, indices)]
    raw_chip = raw_chip[indices]
    anchors = anchors[indices]

    n = len(indices)
    view_start, view_end = -extent, extent
    view_width = 2 * extent
    y_extent = extent
    edges = np.linspace(view_start, view_end, n + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    x_mesh, y_mesh, lower_mask = triangle_mesh(view_start, view_end, n)
    obs_vmax = robust_vmax(observed)
    pred_vmax = robust_vmax(predicted)
    chr14_label, chr8_label = genomic_segment_labels(
        extent, extent, chr8_left_shift_mb
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig = plt.figure(figsize=(7.2, 4.75 if hide_anchor_track else (5.05 if zoom else 5.25)), constrained_layout=True)
    if colorbar_right:
        row_count = 2 if hide_anchor_track else 3
        height_ratios = (5.0, 1.20) if hide_anchor_track else (5.0, 1.12, 0.40)
        grid = fig.add_gridspec(
            row_count,
            4,
            height_ratios=height_ratios,
            width_ratios=(20.0, 0.75, 20.0, 0.75),
        )
        triangles = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 2])]
        color_axes = [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 3])]
        chip_axes = [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 2])]
        anchor_axes = (
            [None, None]
            if hide_anchor_track
            else [fig.add_subplot(grid[2, 0]), fig.add_subplot(grid[2, 2])]
        )
    else:
        if hide_anchor_track:
            grid = fig.add_gridspec(3, 2, height_ratios=(5.0, 0.18, 1.20))
        else:
            grid = fig.add_gridspec(4, 2, height_ratios=(5.0, 0.18, 1.12, 0.40))
        triangles = [fig.add_subplot(grid[0, i]) for i in range(2)]
        color_axes = [fig.add_subplot(grid[1, i]) for i in range(2)]
        chip_axes = [fig.add_subplot(grid[2, i]) for i in range(2)]
        anchor_axes = (
            [None, None]
            if hide_anchor_track
            else [fig.add_subplot(grid[3, i]) for i in range(2)]
        )

    panels = (
        (observed, "Experimental H3K27ac HiChIP", obs_vmax),
        (predicted, "EpiFold prediction", pred_vmax),
    )
    bcl = display_interval("chr14", BCL11B, extent, chr8_left_shift_mb)
    if keep_track_orientation:
        benc_values = (
            (BREAKPOINT8 - BENC_REGION[1]) / 1e6,
            (BREAKPOINT8 - BENC_REGION[0]) / 1e6,
        )
        benc = min(benc_values), max(benc_values)
    else:
        benc = display_interval("chr8", BENC_REGION, extent, chr8_left_shift_mb)
    for idx, (axis, (matrix, title, vmax), caxis) in enumerate(
        zip(triangles, panels, color_axes)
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
        axis.axvline(0, color="#D89000", linestyle=(0, (3, 2)), linewidth=0.9)
        axis.text(
            0.015,
            0.955,
            chr14_label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=5.6,
            color="#333333",
        )
        axis.text(
            0.965,
            0.955,
            chr8_label,
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=5.6,
            color="#333333",
        )
        axis.set(xlim=(view_start, view_end), ylim=(0, y_extent), aspect="equal")
        axis.set_title(title, pad=4, fontweight="bold")
        axis.tick_params(axis="x", labelbottom=False)
        axis.set_ylabel("Half contact separation (Mb)")
        axis.text(
            -0.09,
            1.04,
            chr(ord("a") + idx),
            transform=axis.transAxes,
            fontsize=11,
            fontweight="bold",
            va="bottom",
        )
        cb = fig.colorbar(
            mesh,
            cax=caxis,
            orientation="vertical" if colorbar_right else "horizontal",
        )
        cb.set_label(r"log$_2$(contact count + 1); independent scale", labelpad=1)
        cb.ax.tick_params(length=2, pad=1)

    chip_vmax = max(float(np.percentile(raw_chip, 99.8)) * 1.08, 1.0)
    region_styles = (
        (bcl, "BCL11B", "#6A3D9A", -extent, 0.0),
        (benc, "BENC", "#009E73", 0.0, extent),
    )
    for chip_axis, anchor_axis in zip(chip_axes, anchor_axes):
        chip_axis.fill_between(centers, raw_chip, color="#2878A6", alpha=0.90, linewidth=0)
        chip_axis.plot(centers, raw_chip, color="#174F73", linewidth=0.35)
        chip_axis.axvline(0, color="#D89000", linestyle=(0, (3, 2)), linewidth=0.9)
        chip_axis.set(xlim=(view_start, view_end), ylim=(0, chip_vmax))
        chip_axis.set_ylabel("H3K27ac\nraw coverage")
        chip_axis.tick_params(axis="x", labelbottom=hide_anchor_track)
        if hide_anchor_track:
            chip_axis.set_xlabel(
                "Equal-half derivative coordinate (Mb)"
                if keep_track_orientation
                else "Equal-half concatenated reference coordinate (Mb)"
            )
        chip_axis.spines[["top", "right"]].set_visible(False)
        chip_axis.text(
            view_start + view_width * 0.01,
            chip_vmax * 0.95,
            "chr14 (+)",
            ha="left",
            va="top",
            fontsize=6.1,
        )
        chip_axis.text(
            view_end - view_width * 0.03,
            chip_vmax * 0.95,
            "chr8 (+)",
            ha="right",
            va="top",
            fontsize=6.1,
        )

        if anchor_axis is not None:
            anchor_axis.fill_between(
                centers, 0, anchors, step="mid", color="#E69F00", alpha=0.95, linewidth=0
            )
            anchor_axis.axvline(0, color="#D89000", linestyle=(0, (3, 2)), linewidth=0.9)
            anchor_axis.set(
                xlim=(view_start, view_end),
                ylim=(0, 1.05),
                yticks=(0, 1),
                xlabel=(
                    "Equal-half derivative coordinate (Mb)"
                    if keep_track_orientation
                    else "Equal-half concatenated reference coordinate (Mb)"
                ),
                ylabel="Loop\nanchor",
            )
            anchor_axis.spines[["top", "right"]].set_visible(False)

        for (lo, hi), label, color, valid_lo, valid_hi in region_styles:
            lo = max(lo, valid_lo)
            hi = min(hi, valid_hi)
            if lo >= hi or hi < view_start or lo > view_end:
                continue
            chip_axis.axvspan(lo, hi, color=color, alpha=0.13, linewidth=0)
            if anchor_axis is not None:
                anchor_axis.axvspan(lo, hi, color=color, alpha=0.13, linewidth=0)
            chip_axis.text(
                (lo + hi) / 2,
                chip_vmax * 0.72,
                label,
                color=color,
                fontsize=6.8,
                fontweight="bold",
                ha="center",
                va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.5},
            )

    if flip_chr8_cis_only:
        view_label = "equal-half 2-Mb view" if zoom else "equal-half 4-Mb view"
    else:
        view_label = (
            "equal-half 2-Mb reference-coordinate view"
            if zoom
            else "equal-half 4-Mb reference-coordinate view"
        )
    fig.suptitle(
        f"SJAUL068292  |  BENC/CCDC26–BCL11B  |  {view_label}",
        fontsize=10.2,
        fontweight="bold",
        y=1.035 if colorbar_right else 0.95,
    )

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(output_stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.08)
    fig.savefig(
        output_stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.08
    )
    plt.close(fig)


def main() -> None:
    global BREAKPOINT14, BREAKPOINT8
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_npz", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument(
        "--chr14_window_end",
        type=int,
        default=BREAKPOINT14,
        help="Right endpoint of the displayed chr14 interval (hg38).",
    )
    parser.add_argument(
        "--chr8_window_end",
        type=int,
        default=BREAKPOINT8,
        help="Right endpoint of the displayed chr8 interval (hg38).",
    )
    parser.add_argument("--only_4mb", action="store_true")
    parser.add_argument(
        "--keep_track_orientation",
        action="store_true",
        help="Flip chr8 only in the heatmaps; retain derivative-oriented tracks.",
    )
    parser.add_argument("--hide_anchor_track", action="store_true")
    parser.add_argument("--colorbar_right", action="store_true")
    parser.add_argument("--flip_chr8_cis_only", action="store_true")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    BREAKPOINT14 = args.chr14_window_end
    BREAKPOINT8 = args.chr8_window_end
    plot(
        args.input_npz,
        args.output_dir / f"SJAUL068292_publication_4Mb{args.suffix}",
        zoom=False,
        keep_track_orientation=args.keep_track_orientation,
        hide_anchor_track=args.hide_anchor_track,
        colorbar_right=args.colorbar_right,
        flip_chr8_cis_only=args.flip_chr8_cis_only,
    )
    if not args.only_4mb:
        plot(
            args.input_npz,
            args.output_dir / f"SJAUL068292_publication_junction_2Mb{args.suffix}",
            zoom=True,
            keep_track_orientation=args.keep_track_orientation,
            hide_anchor_track=args.hide_anchor_track,
            colorbar_right=args.colorbar_right,
            flip_chr8_cis_only=args.flip_chr8_cis_only,
        )
    print(f"Wrote publication figures to {args.output_dir}")


if __name__ == "__main__":
    main()
