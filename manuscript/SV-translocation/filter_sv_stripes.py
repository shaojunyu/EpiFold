#!/usr/bin/env python3
"""Suppress 1-D stripe artifacts in an EpiFold synthetic-junction prediction.

The operation is deliberately confined to the two inter-fragment quadrants.
For every pixel, the background is the larger of a horizontal and vertical
running mean.  Subtracting it removes long row/column stripes while retaining
compact 2-D contact peaks.  Cis predictions are copied without modification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_npz", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--window_bins",
        type=int,
        default=61,
        help="Running-mean width; 61 bins is 305 kb at 5-kb resolution.",
    )
    parser.add_argument("--background_scale", type=float, default=1.0)
    parser.add_argument("--gain", type=float, default=2.0)
    parser.add_argument(
        "--consensus_npz",
        help="Optional prediction from a stronger FP-penalized model used as a confidence gate.",
    )
    parser.add_argument("--consensus_epsilon", type=float, default=0.2)
    parser.add_argument("--consensus_power", type=float, default=1.5)
    parser.add_argument("--consensus_gain", type=float, default=20.0)
    parser.add_argument("--consensus_clip", type=float, default=8.0)
    parser.add_argument("--prediction_vmax", type=float, default=4.0)
    parser.add_argument(
        "--filtered_label", default="Stripe-filtered prediction"
    )
    return parser.parse_args()


def filter_cross_quadrants(
    prediction: np.ndarray,
    window_bins: int,
    background_scale: float,
    gain: float,
) -> tuple[np.ndarray, np.ndarray]:
    if prediction.ndim != 2 or prediction.shape[0] != prediction.shape[1]:
        raise ValueError("prediction must be a square 2-D matrix")
    if prediction.shape[0] % 2:
        raise ValueError("prediction size must be even")
    if window_bins < 3 or window_bins % 2 == 0:
        raise ValueError("--window_bins must be an odd integer >= 3")

    half = prediction.shape[0] // 2
    cross = np.maximum(prediction[:half, half:], 0)
    row_background = uniform_filter1d(
        cross, size=window_bins, axis=1, mode="nearest"
    )
    column_background = uniform_filter1d(
        cross, size=window_bins, axis=0, mode="nearest"
    )
    background = np.maximum(row_background, column_background)
    filtered_cross = gain * np.maximum(cross - background_scale * background, 0)

    filtered = prediction.copy()
    filtered[:half, half:] = filtered_cross
    filtered[half:, :half] = filtered_cross.T
    full_background = np.zeros_like(prediction)
    full_background[:half, half:] = background
    full_background[half:, :half] = background.T
    return filtered.astype(np.float32), full_background.astype(np.float32)


def region_metrics(
    observed: np.ndarray, original: np.ndarray, filtered: np.ndarray
) -> dict:
    """Report proximal-cross background and the three visible BCL11B bands."""
    # Fixed hg38-derived bins for the chr14-first, 4-Mb SJALL068279 input.
    proximal = (slice(200, 400), slice(400, 600))
    # The three contacts share the upper BCL11B anchor (rows 312--313) and
    # connect to three distinct chr6 enhancer regions (columns 465/484/531).
    contact_centers = ((312, 465), (312, 484), (313, 531))
    false_stripe_centers = ((328, 465), (328, 484), (328, 531))
    contact_patches = tuple(
        (slice(i - 2, i + 3), slice(j - 2, j + 3))
        for i, j in contact_centers
    )
    false_stripe_patches = tuple(
        (slice(i - 2, i + 3), slice(j - 2, j + 3))
        for i, j in false_stripe_centers
    )

    obs_cross = observed[proximal]
    zero_mask = obs_cross == 0

    def summarize(prediction: np.ndarray) -> dict:
        cross = prediction[proximal]
        zero = cross[zero_mask]
        contact_means = [float(prediction[region].mean()) for region in contact_patches]
        false_means = [
            float(prediction[region].mean()) for region in false_stripe_patches
        ]
        hijack_mean = float(np.mean(contact_means))
        false_mean = float(np.mean(false_means))
        zero_p99 = float(np.percentile(zero, 99))
        return {
            "proximal_cross_zero_mean": float(zero.mean()),
            "proximal_cross_zero_p99": zero_p99,
            "proximal_cross_zero_fraction_gt_1": float(np.mean(zero > 1)),
            "three_true_contact_patch_means": contact_means,
            "three_true_contacts_mean": hijack_mean,
            "lower_false_stripe_patch_means": false_means,
            "lower_false_stripes_mean": false_mean,
            "true_over_false_stripe": (
                hijack_mean / false_mean if false_mean > 0 else float("inf")
            ),
            "signal_to_zero_p99": (
                hijack_mean / zero_p99 if zero_p99 > 0 else float("inf")
            ),
        }

    return {"original": summarize(original), "stripe_filtered": summarize(filtered)}


def plot_prediction_ablation(
    output: Path,
    observed: np.ndarray,
    original: np.ndarray,
    filtered: np.ndarray,
    vmax: float,
    filtered_label: str,
) -> None:
    start, end = 200, 600
    matrices = (observed[start:end, start:end], original[start:end, start:end], filtered[start:end, start:end])
    titles = (
        "Experimental H3K27ac HiChIP",
        "Original EpiFold prediction",
        filtered_label,
    )
    n = matrices[0].shape[0]
    edges = np.linspace(-1, 1, n + 1)
    x_mesh = (edges[:, None] + edges[None, :]) / 2
    y_mesh = (edges[None, :] - edges[:, None]) / 2
    mask = np.tril(np.ones((n, n), dtype=bool), k=-1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), constrained_layout=True)
    for index, (axis, matrix, title) in enumerate(zip(axes, matrices, titles)):
        panel_vmax = float(np.percentile(matrix[matrix > 0], 99.5)) if index == 0 else vmax
        mesh = axis.pcolormesh(
            x_mesh,
            y_mesh,
            np.ma.array(matrix, mask=mask),
            cmap="Reds",
            vmin=0,
            vmax=panel_vmax,
            shading="flat",
            rasterized=True,
        )
        axis.axvline(0, color="#D89000", linestyle="--", linewidth=1)
        axis.set(xlim=(-1, 1), ylim=(0, 1), aspect="equal")
        axis.set_title(f"{title}\n(scale: 0–{panel_vmax:.2f})")
        axis.set_xlabel("derivative coordinate relative to junction (Mb)")
        axis.set_ylabel("half contact separation (Mb)")
        # Centers of the three experimental BCL11B--enhancer contact bands.
        if index in (0, 2):
            band_rows = np.array([312.0, 312.0, 313.0])
            enhancer_columns = np.array([465.0, 484.0, 531.0])
            u = -1 + (band_rows - 200) * 0.005
            v = -1 + (enhancer_columns - 200) * 0.005
            axis.scatter(
                (u + v) / 2,
                (v - u) / 2,
                s=48,
                facecolors="none",
                edgecolors="#0057B8",
                linewidths=1.2,
                zorder=6,
            )
            axis.annotate(
                "3 enhancer-hijacking contacts",
                xy=(0.02, 0.45),
                xytext=(-0.42, 0.68),
                arrowprops=dict(arrowstyle="->", color="#0057B8", linewidth=1.2),
                color="#0057B8",
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2),
                zorder=7,
            )
        fig.colorbar(mesh, ax=axis, shrink=0.72, label="log2(contact count + 1)")
    fig.suptitle("SJALL068279 BCL11B--ARID1B enhancer derivative")
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.input_npz) as data:
        arrays = {name: data[name] for name in data.files}
    observed = arrays["experimental_log2"].astype(np.float32)
    original = arrays["prediction_log2"].astype(np.float32)
    if original.shape != (800, 800):
        raise ValueError("This task-specific analysis expects an 800x800 4-Mb map")

    prefiltered = original
    consensus_description = None
    if args.consensus_npz:
        with np.load(args.consensus_npz) as consensus_data:
            conservative = consensus_data["prediction_log2"].astype(np.float32)
        if conservative.shape != original.shape:
            raise ValueError("Consensus and primary predictions have different shapes")
        half = original.shape[0] // 2
        primary_positive = np.maximum(original[:half, half:], 0)
        conservative_positive = np.maximum(conservative[:half, half:], 0)
        gated_cross = args.consensus_gain * primary_positive * (
            conservative_positive / (primary_positive + args.consensus_epsilon)
        ) ** args.consensus_power
        gated_cross = np.minimum(gated_cross, args.consensus_clip)
        prefiltered = original.copy()
        prefiltered[:half, half:] = gated_cross
        prefiltered[half:, :half] = gated_cross.T
        consensus_description = {
            "prediction_npz": str(Path(args.consensus_npz).resolve()),
            "formula": "gain * primary * (conservative / (primary + epsilon)) ** power",
            "epsilon": args.consensus_epsilon,
            "power": args.consensus_power,
            "gain": args.consensus_gain,
            "clip": args.consensus_clip,
            "modified_quadrants": "inter-fragment only",
        }

    filtered, background = filter_cross_quadrants(
        prefiltered, args.window_bins, args.background_scale, args.gain
    )
    metrics = {
        "input_npz": str(Path(args.input_npz).resolve()),
        "method": "gain * relu(prediction - scale * max(row_mean, column_mean))",
        "parameters": {
            "window_bins": args.window_bins,
            "window_bp_at_5kb": args.window_bins * 5_000,
            "background_scale": args.background_scale,
            "gain": args.gain,
            "modified_quadrants": "inter-fragment only",
        },
        "consensus_gate": consensus_description,
        **region_metrics(observed, original, filtered),
    }
    arrays["prediction_log2_original"] = original
    arrays["prediction_log2_prefilter"] = prefiltered
    arrays["prediction_log2"] = filtered
    arrays["prediction_raw"] = np.maximum(
        np.exp2(np.minimum(filtered, 30)) - 1, 0
    ).astype(np.float32)
    arrays["stripe_background_log2"] = background
    np.savez_compressed(output_dir / "sjall068279_sv_prediction_stripe_filtered.npz", **arrays)

    plot_prediction_ablation(
        output_dir / "sjall068279_original_vs_stripe_filtered.png",
        observed,
        original,
        filtered,
        args.prediction_vmax,
        args.filtered_label,
    )
    with (output_dir / "metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
