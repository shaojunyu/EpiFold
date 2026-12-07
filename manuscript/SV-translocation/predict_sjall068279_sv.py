#!/usr/bin/env python3
"""Predict and evaluate the SJALL068279 ARID1B--BCL11B translocation.

The derivative chromosome carrying the ARID1B enhancer and BCL11B is
constructed as

    chr6[:156489324] + reverse_complement(chr14[:99619702])

using the hg38 breakpoints reported in Supplementary Table 3 of Montefiori
et al. (Cancer Discovery, 2021).  A 4-Mb model input is made from the 2 Mb
immediately upstream of both breakpoints, with the chr14 fragment in reverse
orientation.  The matched experimental matrix is
assembled from the two cis blocks and the chr6-by-chr14 trans block in the
sample's 5-kb cooler.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cooler
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch

from epifold.data.sources import BigWigFeatureSource, SequenceFeatureSource
from epifold.lighting import EpiFoldLightning


DEFAULT_BP6 = 156_489_324
DEFAULT_BP14 = 99_619_702
# Ensembl GRCh38 coordinates, used only to summarize contacts into BCL11B.
BCL11B_START = 99_169_287
BCL11B_END = 99_272_197
# The strongest distal chr6 hotspot contacting BCL11B in this sample.  This is
# defined from the experimental BCL11B contact profile at 5-kb resolution.
ARID1B_ENHANCER_START = 156_155_000
ARID1B_ENHANCER_END = 156_165_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict the SJALL068279 ARID1B--BCL11B derivative chromosome."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cool_file", required=True)
    parser.add_argument("--bw_file", required=True)
    parser.add_argument(
        "--peak_bw_file",
        default=None,
        help="Optional binary loop-anchor bigWig used as an extra input channel.",
    )
    parser.add_argument(
        "--bw_transform",
        choices=("log", "none"),
        default="log",
        help="Transform expected by the checkpoint for its bigWig input.",
    )
    parser.add_argument(
        "--prediction_label",
        default="EpiFold SV prediction",
        help="Prediction-panel title used in triangle plots.",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--breakpoint_chr6", type=int, default=DEFAULT_BP6)
    parser.add_argument("--breakpoint_chr14", type=int, default=DEFAULT_BP14)
    parser.add_argument("--window_size", type=int, default=4_000_000)
    parser.add_argument("--resolution", type=int, default=5_000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--no_rc_ensemble",
        action="store_true",
        help="Disable reverse-complement ensembling.",
    )
    parser.add_argument(
        "--chr14_first",
        action="store_true",
        help=(
            "Orient the same derivative chromosome as chr14-left(+) followed "
            "by chr6-left(-). This is the reverse complement of the default."
        ),
    )
    parser.add_argument("--junction_distance_alpha", type=float, default=1.0)
    parser.add_argument("--junction_distance_strength", type=float, default=1.0)
    return parser.parse_args()


class JunctionDistanceEmbedding(torch.nn.Module):
    """Inference-only distance calibration for pairs crossing the midpoint."""

    def __init__(
        self, base: torch.nn.Embedding, alpha: float, strength: float
    ) -> None:
        super().__init__()
        if not 0 <= alpha <= 1 or not 0 <= strength <= 1:
            raise ValueError("Distance alpha and strength must be in [0, 1]")
        self.base = base
        self.alpha = alpha
        self.strength = strength

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        native = self.base(distances)
        if self.alpha == 1 or self.strength == 0:
            return native
        n = distances.shape[-1]
        positions = torch.arange(n, device=distances.device)
        left = positions < n // 2
        cross = torch.logical_xor(left[:, None], left[None, :])
        effective = torch.round(distances.float() * self.alpha).long()
        adjusted = torch.lerp(native, self.base(effective), self.strength)
        return torch.where(cross.unsqueeze(-1), adjusted, native)


def _cool_chrom(clr: cooler.Cooler, chrom: str) -> str:
    if chrom in clr.chromnames:
        return chrom
    bare = chrom.removeprefix("chr")
    if bare in clr.chromnames:
        return bare
    raise KeyError(f"Chromosome {chrom!r} is absent from {clr.filename}")


def _nearest_bin_edge(position: int, resolution: int) -> int:
    return ((position + resolution // 2) // resolution) * resolution


def build_derivative_input(
    bw_file: str,
    peak_bw_file: str | None,
    bp6: int,
    bp14: int,
    window_size: int,
    chr14_first: bool = False,
    bw_transform: str = "log",
) -> tuple[np.ndarray, dict]:
    if window_size % 2:
        raise ValueError("window_size must be even")
    half = window_size // 2
    if chr14_first:
        pieces = [
            ("chr14", bp14 - half, bp14, False),
            ("chr6", bp6 - half, bp6, True),
        ]
    else:
        pieces = [
            ("chr6", bp6 - half, bp6, False),
            ("chr14", bp14 - half, bp14, True),
        ]
    sequence_source = SequenceFeatureSource(genome="hg38")
    signal_files = [bw_file] + ([peak_bw_file] if peak_bw_file else [])
    signal_transforms = [bw_transform] + (["none"] if peak_bw_file else [])
    signal_source = BigWigFeatureSource(signal_files, transforms=signal_transforms)

    sequence = np.concatenate(
        [
            sequence_source.fetch(chrom, start, end, rc=rc)
            for chrom, start, end, rc in pieces
        ],
        axis=-1,
    ).astype(np.float32)
    signal = np.concatenate(
        [
            signal_source.fetch(chrom, start, end, rc=rc)
            for chrom, start, end, rc in pieces
        ],
        axis=-1,
    ).astype(np.float32)
    inputs = np.concatenate([sequence, signal], axis=0)
    expected_channels = 6 if peak_bw_file else 5
    if inputs.shape != (expected_channels, window_size):
        raise ValueError(f"Unexpected derivative input shape: {inputs.shape}")
    metadata = {
        "derivative": "ARID1B-enhancer--BCL11B derivative",
        "orientation": (
            "chr14_left_plus__chr6_left_minus"
            if chr14_first
            else "chr6_left_plus__chr14_left_minus"
        ),
        "input_segments": [
            {
                "chrom": chrom,
                "start": start,
                "end": end,
                "strand": "-" if rc else "+",
            }
            for chrom, start, end, rc in pieces
        ],
        "input_breakpoint_offset": half,
        "bw_transform": bw_transform,
        "peak_bw_file": str(Path(peak_bw_file).resolve()) if peak_bw_file else None,
    }
    return inputs, metadata


def build_experimental_matrix(
    cool_file: str,
    bp6: int,
    bp14: int,
    window_size: int,
    resolution: int,
    chr14_first: bool = False,
) -> tuple[np.ndarray, dict]:
    if window_size % (2 * resolution):
        raise ValueError("window_size/2 must be divisible by resolution")
    half = window_size // 2
    clr = cooler.Cooler(cool_file)
    if clr.binsize != resolution:
        raise ValueError(f"Cooler bin size is {clr.binsize}, expected {resolution}")

    # Reference-aligned 5-kb bins cannot represent the base-pair junction
    # exactly. Use the closest bin edges and record the offsets explicitly.
    edge6 = _nearest_bin_edge(bp6, resolution)
    edge14 = _nearest_bin_edge(bp14, resolution)
    region6 = (edge6 - half, edge6)
    region14 = (edge14 - half, edge14)
    chrom6 = _cool_chrom(clr, "chr6")
    chrom14 = _cool_chrom(clr, "chr14")
    r6 = f"{chrom6}:{region6[0]}-{region6[1]}"
    r14 = f"{chrom14}:{region14[0]}-{region14[1]}"
    matrix = clr.matrix(balance=False)
    cis6 = np.asarray(matrix.fetch(r6), dtype=np.float32)
    cis14_reference = np.asarray(matrix.fetch(r14), dtype=np.float32)
    trans_reference = np.asarray(matrix.fetch(r6, r14), dtype=np.float32)
    # The chr14-left fragment is reversed on the synthetic derivative.
    cis14 = cis14_reference[::-1, ::-1]
    trans = trans_reference[:, ::-1]
    n = half // resolution
    for name, value in (("cis6", cis6), ("cis14", cis14), ("trans", trans)):
        if value.shape != (n, n):
            raise ValueError(f"Unexpected {name} shape: {value.shape}, expected {(n, n)}")
    raw = np.block([[cis6, trans], [trans.T, cis14]])
    if chr14_first:
        # Reorient the same derivative chromosome, rather than constructing a
        # different head-to-tail junction.
        raw = raw[::-1, ::-1].copy()
    metadata = {
        "target_regions": {
            "chr6_left": {"start": region6[0], "end": region6[1]},
            "chr14_left": {
                "start": region14[0],
                "end": region14[1],
                "strand": "-",
            },
        },
        "target_bin_edge_chr6": edge6,
        "target_bin_edge_chr14": edge14,
        "target_edge_minus_breakpoint_chr6": edge6 - bp6,
        "target_edge_minus_breakpoint_chr14": edge14 - bp14,
        "matrix_orientation": (
            "chr14_left_plus__chr6_left_minus"
            if chr14_first
            else "chr6_left_plus__chr14_left_minus"
        ),
    }
    return raw, metadata


@torch.inference_mode()
def predict(
    checkpoint: str,
    inputs: np.ndarray,
    device_name: str,
    rc_ensemble: bool,
    junction_distance_alpha: float = 1.0,
    junction_distance_strength: float = 1.0,
) -> np.ndarray:
    device = torch.device(device_name)
    model = EpiFoldLightning.load_from_checkpoint(checkpoint, map_location="cpu")
    model.to(device).eval()
    model.freeze()
    if junction_distance_alpha != 1.0 or junction_distance_strength != 1.0:
        rel_pos_emb = model.model.rel_pos_emb
        if not isinstance(rel_pos_emb, torch.nn.Embedding):
            raise ValueError("Checkpoint lacks a standard relative-distance embedding")
        model.model.rel_pos_emb = JunctionDistanceEmbedding(
            rel_pos_emb, junction_distance_alpha, junction_distance_strength
        )
    x = torch.from_numpy(inputs).unsqueeze(0).to(device)

    def run(value: torch.Tensor) -> torch.Tensor:
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(value)
        else:
            output = model(value)
        if isinstance(output, tuple):
            output = output[0]
        return output.float()

    prediction = run(x)
    if rc_ensemble:
        # Sequence channels are complemented; every signal channel is retained.
        channel_order = torch.tensor(
            [3, 2, 1, 0, *range(4, x.shape[1])], device=device
        )
        rc_input = x.index_select(1, channel_order).flip(-1)
        rc_prediction = run(rc_input).flip((-1, -2))
        prediction = (prediction + rc_prediction) / 2
    return prediction[0, 0].cpu().numpy().astype(np.float32)


def _safe_correlation(func, observed: np.ndarray, predicted: np.ndarray) -> float:
    observed = observed.ravel()
    predicted = predicted.ravel()
    valid = np.isfinite(observed) & np.isfinite(predicted)
    if valid.sum() < 2 or np.unique(observed[valid]).size < 2:
        return float("nan")
    return float(func(observed[valid], predicted[valid]).statistic)


def block_metrics(observed_log: np.ndarray, predicted_log: np.ndarray) -> dict:
    residual = predicted_log - observed_log
    return {
        "n_pixels": int(observed_log.size),
        "observed_nonzero_fraction": float(np.mean(observed_log > 0)),
        "mse_log2": float(np.mean(residual**2)),
        "mae_log2": float(np.mean(np.abs(residual))),
        "pearson_log2": _safe_correlation(pearsonr, observed_log, predicted_log),
        "spearman_log2": _safe_correlation(spearmanr, observed_log, predicted_log),
    }


def add_top_contact_metrics(
    metrics: dict,
    observed_log: np.ndarray,
    predicted_log: np.ndarray,
    fraction: float = 0.01,
) -> None:
    observed = observed_log.ravel()
    predicted = predicted_log.ravel()
    k = max(1, int(np.ceil(observed.size * fraction)))
    observed_top = np.argpartition(observed, -k)[-k:]
    predicted_top = np.argpartition(predicted, -k)[-k:]
    overlap = np.intersect1d(observed_top, predicted_top).size
    background_mean = float(predicted.mean())
    metrics["top_fraction"] = fraction
    metrics["top_k"] = k
    metrics["top_contact_overlap_fraction"] = float(overlap / k)
    metrics["prediction_at_observed_top_mean_log2"] = float(
        predicted[observed_top].mean()
    )
    metrics["prediction_background_mean_log2"] = background_mean
    metrics["prediction_top_enrichment_log2"] = float(
        predicted[observed_top].mean() - background_mean
    )


def write_top_contacts(
    output: Path,
    observed_raw: np.ndarray,
    predicted_log: np.ndarray,
    target_metadata: dict,
    resolution: int,
    limit: int = 200,
) -> None:
    flat_order = np.argsort(observed_raw.ravel())[::-1][:limit]
    pred_order = np.argsort(predicted_log.ravel())[::-1]
    pred_rank = np.empty(pred_order.size, dtype=np.int64)
    pred_rank[pred_order] = np.arange(1, pred_order.size + 1)
    start6 = target_metadata["target_regions"]["chr6_left"]["start"]
    end14 = target_metadata["target_regions"]["chr14_left"]["end"]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=[
                "experimental_rank",
                "chr6_start",
                "chr6_end",
                "chr14_start",
                "chr14_end",
                "experimental_raw_count",
                "experimental_log2_count_plus_1",
                "predicted_log2_count_plus_1",
                "predicted_rank",
            ],
        )
        writer.writeheader()
        for rank, flat_index in enumerate(flat_order, start=1):
            i, j = np.unravel_index(flat_index, observed_raw.shape)
            writer.writerow(
                {
                    "experimental_rank": rank,
                    "chr6_start": start6 + i * resolution,
                    "chr6_end": start6 + (i + 1) * resolution,
                    "chr14_start": end14 - (j + 1) * resolution,
                    "chr14_end": end14 - j * resolution,
                    "experimental_raw_count": float(observed_raw[i, j]),
                    "experimental_log2_count_plus_1": float(
                        np.log2(observed_raw[i, j] + 1)
                    ),
                    "predicted_log2_count_plus_1": float(predicted_log[i, j]),
                    "predicted_rank": int(pred_rank[flat_index]),
                }
            )


def bcl11b_profile_metrics(
    output: Path,
    observed_cross_raw: np.ndarray,
    predicted_cross_log: np.ndarray,
    target_metadata: dict,
    resolution: int,
) -> dict:
    """Compare the chr6 profile of contacts aggregated across BCL11B."""
    start6 = target_metadata["target_regions"]["chr6_left"]["start"]
    end14 = target_metadata["target_regions"]["chr14_left"]["end"]
    gene_j0 = max(0, (end14 - BCL11B_END) // resolution)
    gene_j1 = min(
        observed_cross_raw.shape[1],
        (end14 - BCL11B_START + resolution - 1) // resolution,
    )
    observed_profile = observed_cross_raw[:, gene_j0:gene_j1].sum(axis=1)
    predicted_cross_raw = np.maximum(np.exp2(predicted_cross_log) - 1, 0)
    predicted_profile = predicted_cross_raw[:, gene_j0:gene_j1].sum(axis=1)
    observed_order = np.argsort(observed_profile)[::-1]
    predicted_order = np.argsort(predicted_profile)[::-1]
    predicted_rank = np.empty(predicted_order.size, dtype=np.int64)
    observed_rank = np.empty(observed_order.size, dtype=np.int64)
    predicted_rank[predicted_order] = np.arange(1, predicted_order.size + 1)
    observed_rank[observed_order] = np.arange(1, observed_order.size + 1)
    observed_peak = int(observed_order[0])
    predicted_peak = int(predicted_order[0])

    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            delimiter="\t",
            fieldnames=[
                "chr6_start",
                "chr6_end",
                "experimental_bcl11b_contact_sum",
                "predicted_bcl11b_contact_sum",
                "experimental_rank",
                "predicted_rank",
            ],
        )
        writer.writeheader()
        for i in range(observed_profile.size):
            writer.writerow(
                {
                    "chr6_start": start6 + i * resolution,
                    "chr6_end": start6 + (i + 1) * resolution,
                    "experimental_bcl11b_contact_sum": float(observed_profile[i]),
                    "predicted_bcl11b_contact_sum": float(predicted_profile[i]),
                    "experimental_rank": int(observed_rank[i]),
                    "predicted_rank": int(predicted_rank[i]),
                }
            )

    observed_total = float(observed_profile.sum())
    predicted_total = float(predicted_profile.sum())
    return {
        "bcl11b_interval_hg38": {
            "chrom": "chr14",
            "start": BCL11B_START,
            "end": BCL11B_END,
        },
        "bcl11b_target_bins": {"start": int(gene_j0), "end": int(gene_j1)},
        "profile_pearson": _safe_correlation(
            pearsonr, observed_profile, predicted_profile
        ),
        "profile_spearman": _safe_correlation(
            spearmanr, observed_profile, predicted_profile
        ),
        "experimental_peak_chr6_start": start6 + observed_peak * resolution,
        "predicted_peak_chr6_start": start6 + predicted_peak * resolution,
        "peak_distance_bp": abs(observed_peak - predicted_peak) * resolution,
        "experimental_peak_predicted_rank": int(predicted_rank[observed_peak]),
        "predicted_peak_experimental_rank": int(observed_rank[predicted_peak]),
        "top10_bin_overlap": int(
            np.intersect1d(observed_order[:10], predicted_order[:10]).size
        ),
        "experimental_raw_contact_sum": observed_total,
        "predicted_raw_contact_sum": predicted_total,
        "predicted_over_experimental_contact_sum": (
            predicted_total / observed_total if observed_total else float("nan")
        ),
    }


def plot_comparison(
    output: Path,
    observed_log: np.ndarray,
    predicted_log: np.ndarray,
    window_size: int,
) -> None:
    residual = predicted_log - observed_log
    combined = np.concatenate([observed_log.ravel(), predicted_log.ravel()])
    vmax = float(np.nanpercentile(combined, 99.5))
    rmax = float(max(np.nanpercentile(np.abs(residual), 99.5), 1e-6))
    half_mb = window_size / 2e6
    extent = [-half_mb, half_mb, half_mb, -half_mb]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), constrained_layout=True)
    im0 = axes[0].imshow(
        observed_log, cmap="YlOrRd", vmin=0, vmax=vmax, extent=extent,
        interpolation="nearest", rasterized=True,
    )
    axes[0].set_title("Experimental H3K27ac HiChIP")
    axes[1].imshow(
        predicted_log, cmap="YlOrRd", vmin=0, vmax=vmax, extent=extent,
        interpolation="nearest", rasterized=True,
    )
    axes[1].set_title("EpiFold SV prediction")
    im2 = axes[2].imshow(
        residual, cmap="coolwarm", vmin=-rmax, vmax=rmax, extent=extent,
        interpolation="nearest", rasterized=True,
    )
    axes[2].set_title("Prediction - experiment")
    for axis in axes:
        axis.axvline(0, color="black", linestyle="--", linewidth=0.8)
        axis.axhline(0, color="black", linestyle="--", linewidth=0.8)
        axis.set_xlabel("derivative coordinate relative to junction (Mb)")
        axis.set_ylabel("derivative coordinate relative to junction (Mb)")
    fig.colorbar(im0, ax=axes[:2], shrink=0.82, label="log2(contact count + 1)")
    fig.colorbar(im2, ax=axes[2], shrink=0.82, label="log2 residual")
    fig.suptitle(
        "SJALL068279: chr6-left | reverse(chr14-left) (ARID1B enhancer--BCL11B)"
    )
    fig.savefig(output, dpi=200)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def plot_triangle_comparison(
    output: Path,
    observed_log: np.ndarray,
    predicted_log: np.ndarray,
    coordinate_start_mb: float,
    coordinate_end_mb: float,
    prediction_vmax: float | None = None,
    annotate_hijacking: bool = False,
    chr14_first: bool = False,
    prediction_label: str = "EpiFold SV prediction",
) -> None:
    """Draw paper-style triangular contact maps with independent color scales."""
    if observed_log.shape != predicted_log.shape or observed_log.shape[0] != observed_log.shape[1]:
        raise ValueError("Triangle plots require equally sized square matrices")
    n = observed_log.shape[0]
    edges = np.linspace(coordinate_start_mb, coordinate_end_mb, n + 1)
    row_edges = edges[:, None]
    col_edges = edges[None, :]
    x_mesh = (row_edges + col_edges) / 2
    y_mesh = (col_edges - row_edges) / 2
    lower_mask = np.tril(np.ones((n, n), dtype=bool), k=-1)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    for panel_index, (axis, matrix, title) in enumerate((
        (axes[0], observed_log, "Experimental H3K27ac HiChIP"),
        (axes[1], predicted_log, prediction_label),
    )):
        shown = np.ma.array(matrix, mask=lower_mask)
        nonzero = np.asarray(matrix)[np.asarray(matrix) > 0]
        vmax = float(np.percentile(nonzero, 99.5)) if nonzero.size else 1.0
        if panel_index == 1 and prediction_vmax is not None:
            vmax = float(prediction_vmax)
        mesh = axis.pcolormesh(
            x_mesh,
            y_mesh,
            shown,
            cmap="Reds",
            vmin=0,
            vmax=vmax,
            shading="flat",
            rasterized=True,
        )
        axis.axvline(0, color="#D89000", linestyle="--", linewidth=1.0)
        axis.set_xlim(coordinate_start_mb, coordinate_end_mb)
        axis.set_ylim(0, (coordinate_end_mb - coordinate_start_mb) / 2)
        axis.set_aspect("equal")
        axis.set_title(f"{title}\n(independent scale: 0–{vmax:.2f})")
        axis.set_xlabel("derivative coordinate relative to junction (Mb)")
        axis.set_ylabel("half contact separation (Mb)")
        if annotate_hijacking:
            # Convert the two derivative-coordinate anchors (u, v) into the
            # paper-style triangle coordinates x=(u+v)/2, y=(v-u)/2.
            if chr14_first:
                bcl11b = np.array(
                    [
                        (BCL11B_START - DEFAULT_BP14) / 1e6,
                        (BCL11B_END - DEFAULT_BP14) / 1e6,
                    ]
                )
                enhancer = np.array(
                    [
                        (DEFAULT_BP6 - ARID1B_ENHANCER_END) / 1e6,
                        (DEFAULT_BP6 - ARID1B_ENHANCER_START) / 1e6,
                    ]
                )
                u0, u1 = bcl11b
                v0, v1 = enhancer
            else:
                enhancer = np.array(
                    [
                        (ARID1B_ENHANCER_START - DEFAULT_BP6) / 1e6,
                        (ARID1B_ENHANCER_END - DEFAULT_BP6) / 1e6,
                    ]
                )
                bcl11b = np.array(
                    [
                        (DEFAULT_BP14 - BCL11B_END) / 1e6,
                        (DEFAULT_BP14 - BCL11B_START) / 1e6,
                    ]
                )
                u0, u1 = enhancer
                v0, v1 = bcl11b
            contact_polygon = np.array(
                [
                    ((u0 + v0) / 2, (v0 - u0) / 2),
                    ((u0 + v1) / 2, (v1 - u0) / 2),
                    ((u1 + v1) / 2, (v1 - u1) / 2),
                    ((u1 + v0) / 2, (v0 - u1) / 2),
                ]
            )
            center = contact_polygon.mean(axis=0)
            axis.add_patch(
                Polygon(
                    contact_polygon,
                    closed=True,
                    facecolor="#00A6D6",
                    edgecolor="#0057B8",
                    linewidth=1.8,
                    alpha=0.22,
                    zorder=5,
                )
            )
            axis.plot(
                enhancer,
                [0.012, 0.012],
                color="#0057B8",
                linewidth=5,
                solid_capstyle="butt",
                zorder=6,
            )
            axis.plot(
                bcl11b,
                [0.012, 0.012],
                color="#663399",
                linewidth=5,
                solid_capstyle="butt",
                zorder=6,
            )
            annotation_box = dict(
                boxstyle="round,pad=0.2", facecolor="white", alpha=0.88,
                edgecolor="none",
            )
            axis.annotate(
                "ARID1B distal\nenhancer hotspot",
                xy=(enhancer.mean(), 0.012),
                xytext=((0.67 if chr14_first else -0.72), 0.20),
                arrowprops=dict(arrowstyle="->", color="#0057B8", linewidth=1.2),
                color="#0057B8",
                fontsize=8.5,
                ha="center",
                bbox=annotation_box,
                zorder=7,
            )
            axis.annotate(
                "BCL11B gene body",
                xy=(bcl11b.mean(), 0.012),
                xytext=((-0.68 if chr14_first else 0.66), 0.14),
                arrowprops=dict(arrowstyle="->", color="#663399", linewidth=1.2),
                color="#663399",
                fontsize=8.5,
                ha="center",
                bbox=annotation_box,
                zorder=7,
            )
            axis.annotate(
                "enhancer-hijacking\ncontacts",
                xy=center,
                xytext=((-0.43 if chr14_first else 0.43), 0.60),
                arrowprops=dict(arrowstyle="->", color="#0057B8", linewidth=1.4),
                color="#0057B8",
                fontsize=9,
                fontweight="bold",
                ha="center",
                bbox=annotation_box,
                zorder=7,
            )
        fig.colorbar(mesh, ax=axis, shrink=0.72, label="log2(contact count + 1)")
    derivative_label = (
        "BCL11B--ARID1B enhancer" if chr14_first else "ARID1B enhancer--BCL11B"
    )
    fig.suptitle(f"SJALL068279 {derivative_label} derivative | paper-style triangle")
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.window_size != 4_000_000 or args.resolution != 5_000:
        raise ValueError("The trained model requires --window_size 4000000 --resolution 5000")

    inputs, input_metadata = build_derivative_input(
        args.bw_file,
        args.peak_bw_file,
        args.breakpoint_chr6,
        args.breakpoint_chr14,
        args.window_size,
        chr14_first=args.chr14_first,
        bw_transform=args.bw_transform,
    )
    observed_raw, target_metadata = build_experimental_matrix(
        args.cool_file,
        args.breakpoint_chr6,
        args.breakpoint_chr14,
        args.window_size,
        args.resolution,
        chr14_first=args.chr14_first,
    )
    prediction_log = predict(
        args.checkpoint,
        inputs,
        args.device,
        rc_ensemble=not args.no_rc_ensemble,
        junction_distance_alpha=args.junction_distance_alpha,
        junction_distance_strength=args.junction_distance_strength,
    )
    if prediction_log.shape != observed_raw.shape:
        raise ValueError(
            f"Prediction shape {prediction_log.shape} != target shape {observed_raw.shape}"
        )
    observed_log = np.log2(observed_raw + 1).astype(np.float32)
    # Existing biological metrics are defined as chr6-by-chr14. Convert only
    # for those calculations while retaining chr14-first arrays in outputs.
    canonical_observed_raw = (
        observed_raw[::-1, ::-1] if args.chr14_first else observed_raw
    )
    canonical_observed_log = (
        observed_log[::-1, ::-1] if args.chr14_first else observed_log
    )
    canonical_prediction_log = (
        prediction_log[::-1, ::-1] if args.chr14_first else prediction_log
    )
    half_bins = prediction_log.shape[0] // 2
    cross_observed = canonical_observed_log[:half_bins, half_bins:]
    cross_predicted = canonical_prediction_log[:half_bins, half_bins:]
    cross_raw = canonical_observed_raw[:half_bins, half_bins:]
    proximal_bins = 1_000_000 // args.resolution
    bcl11b_metrics = bcl11b_profile_metrics(
        output_dir / "bcl11b_contact_profile.tsv",
        cross_raw,
        cross_predicted,
        target_metadata,
        args.resolution,
    )

    metrics = {
        "sample": "SJALL068279_D1",
        "sv": "ARID1B--BCL11B reciprocal translocation",
        "breakpoints_hg38": {
            "chr6": args.breakpoint_chr6,
            "chr14": args.breakpoint_chr14,
            "reported_reciprocal_chr6": 156_489_330,
            "reported_reciprocal_chr14": 99_619_704,
        },
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "rc_ensemble": not args.no_rc_ensemble,
        "junction_distance_override": {
            "alpha": args.junction_distance_alpha,
            "strength": args.junction_distance_strength,
        },
        "chr14_first": args.chr14_first,
        "whole_matrix": block_metrics(observed_log, prediction_log),
        "cross_junction": block_metrics(cross_observed, cross_predicted),
        "cross_junction_proximal_1mb": block_metrics(
            cross_observed[-proximal_bins:, :proximal_bins],
            cross_predicted[-proximal_bins:, :proximal_bins],
        ),
        "bcl11b_contact_profile": bcl11b_metrics,
        **input_metadata,
        **target_metadata,
    }
    add_top_contact_metrics(metrics["cross_junction"], cross_observed, cross_predicted)
    add_top_contact_metrics(
        metrics["cross_junction_proximal_1mb"],
        cross_observed[-proximal_bins:, :proximal_bins],
        cross_predicted[-proximal_bins:, :proximal_bins],
    )

    np.savez_compressed(
        output_dir / "sjall068279_sv_prediction.npz",
        derivative_input=inputs,
        experimental_raw=observed_raw,
        experimental_log2=observed_log,
        prediction_log2=prediction_log,
        prediction_raw=np.maximum(np.exp2(prediction_log) - 1, 0).astype(np.float32),
    )
    write_top_contacts(
        output_dir / "top_experimental_cross_contacts.tsv",
        cross_raw,
        cross_predicted,
        target_metadata,
        args.resolution,
    )
    plot_comparison(
        output_dir / "sjall068279_sv_experiment_vs_prediction.png",
        observed_log,
        prediction_log,
        args.window_size,
    )
    plot_triangle_comparison(
        output_dir / "sjall068279_sv_triangle_full.png",
        observed_log,
        prediction_log,
        -args.window_size / 2e6,
        args.window_size / 2e6,
        chr14_first=args.chr14_first,
        prediction_label=args.prediction_label,
    )
    zoom_start = prediction_log.shape[0] // 4
    zoom_end = prediction_log.shape[0] * 3 // 4
    plot_triangle_comparison(
        output_dir / "sjall068279_sv_triangle_junction_2mb.png",
        observed_log[zoom_start:zoom_end, zoom_start:zoom_end],
        prediction_log[zoom_start:zoom_end, zoom_start:zoom_end],
        -args.window_size / 4e6,
        args.window_size / 4e6,
        prediction_vmax=4.0,
        annotate_hijacking=True,
        chr14_first=args.chr14_first,
        prediction_label=args.prediction_label,
    )
    with (output_dir / "metrics.json").open("w") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Wrote results to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
