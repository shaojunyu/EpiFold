#!/usr/bin/env python3
"""Predict the three BCL11B rearrangements shown in Montefiori et al. Fig. 3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cooler
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch

from epifold.data.sources import BigWigFeatureSource, SequenceFeatureSource
from epifold.lighting import EpiFoldLightning


BCL11B = (99_169_287, 99_272_197)  # GRCh38, Ensembl

CASES = {
    "SJALL068279": {
        "accession": "GSM5028224",
        "sv": "ARID1B--BCL11B",
        "left": ("chr6", 156_489_324, "+"),
        "right": ("chr14", 99_619_702, "-"),
        "bcl11b_side": "right",
        "cool": "GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool",
        "bw": "GSM5028224_SJALL068279_D1.coverage.bw",
        "anchor_bw": "GSM5028224_SJALL068279_loop_anchors.binary.bw",
        "junction_note": "6:156489324(+)>14:99619702(+)",
    },
    "SJAUL068292": {
        "accession": "GSM5028225",
        "sv": "BENC/CCDC26--BCL11B",
        # Supplementary Table 3 reports the breakpoints in hg19
        # (14:99922115 and 8:130458849), whereas the sequence, bigWig and
        # cooler inputs used here are hg38.  The lifted positions are also the
        # exact right-hand interval boundaries printed in Fig. 3E.
        "left": ("chr14", 99_604_887, "+"),
        "right": ("chr8", 129_966_283, "-"),
        "bcl11b_side": "left",
        "cool": "GSM5028225_H3K27ac_HiChIP_SJAUL068292_5kb.cool",
        "bw": "GSM5028225_SJAUL068292_D1.coverage.bw",
        "anchor_bw": "GSM5028225_SJAUL068292_loop_anchors.binary.bw",
        "manual_anchors": [("chr14", BCL11B[0], BCL11B[1])],
        "junction_note": (
            "hg38 14:99604887(+)>8:129966283(+) "
            "[Supplementary Table 3 hg19: 14:99922115(+)>8:130458849(+)]"
        ),
    },
    "SJMPAL011914": {
        "accession": "GSM5028226",
        "sv": "CDK6--BCL11B",
        "left": ("chr7", 92_429_630, "+"),
        "right": ("chr14", 99_420_560, "-"),
        "bcl11b_side": "right",
        "cool": "GSM5028226_H3K27ac_HiChIP_SJMPAL011914_5kb.cool",
        "bw": "GSM5028226_SJMPAL011914.coverage.bw",
        "anchor_bw": "GSM5028226_SJMPAL011914_loop_anchors.binary.bw",
        "junction_note": "7:92429630(+)>14:99420560(+); reciprocal has 21-nt insertion",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--window_size", type=int, default=4_000_000)
    parser.add_argument("--resolution", type=int, default=5_000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--right_strand_override",
        choices=("+", "-"),
        help="Prediction-only override of the second derivative segment orientation.",
    )
    parser.add_argument(
        "--left_breakpoint_offset_bp",
        type=int,
        default=0,
        help=(
            "Prediction-only offset applied to the endpoint of the first "
            "derivative segment (for coordinate-window sensitivity checks)."
        ),
    )
    parser.add_argument(
        "--right_breakpoint_offset_bp",
        type=int,
        default=0,
        help=(
            "Prediction-only offset applied to the endpoint of the second "
            "derivative segment (for coordinate-window sensitivity checks)."
        ),
    )
    parser.add_argument(
        "--rc_ensemble",
        action="store_true",
        help="Average the forward prediction with a reverse-complement prediction.",
    )
    parser.add_argument(
        "--manual_anchors",
        action="store_true",
        help="Set case-specific diagnostic anchor intervals to one after stitching.",
    )
    parser.add_argument(
        "--junction_distance_alpha",
        type=float,
        default=1.0,
        help="Effective-distance multiplier for pairs crossing the midpoint junction.",
    )
    parser.add_argument(
        "--junction_distance_strength",
        type=float,
        default=1.0,
        help="Interpolation strength between native and shortened distance embeddings.",
    )
    return parser.parse_args()


def cool_chrom(clr: cooler.Cooler, chrom: str) -> str:
    if chrom in clr.chromnames:
        return chrom
    bare = chrom.removeprefix("chr")
    if bare in clr.chromnames:
        return bare
    raise KeyError(chrom)


def nearest_edge(position: int, resolution: int) -> int:
    return ((position + resolution // 2) // resolution) * resolution


def segment_interval(
    segment: tuple[str, int, str], half: int, derivative_side: str
) -> tuple[int, int]:
    chrom, breakpoint, strand = segment
    if derivative_side == "left":
        if strand == "+":
            return breakpoint - half, breakpoint
        if strand == "-":
            return breakpoint, breakpoint + half
    elif derivative_side == "right":
        if strand == "+":
            return breakpoint, breakpoint + half
        if strand == "-":
            return breakpoint - half, breakpoint
    raise ValueError(
        f"Unsupported derivative side/strand for {chrom}: {derivative_side}/{strand}"
    )


def build_input(
    case: dict, bw_path: Path, anchor_bw_path: Path, window_size: int
) -> np.ndarray:
    half = window_size // 2
    seq_source = SequenceFeatureSource(genome="hg38")
    bw_source = BigWigFeatureSource(str(bw_path), transforms="log")
    anchor_source = BigWigFeatureSource(str(anchor_bw_path), transforms=None)
    seq_pieces = []
    bw_pieces = []
    anchor_pieces = []
    for segment_index, segment in enumerate((case["left"], case["right"])):
        chrom, _, strand = segment
        derivative_side = "left" if segment_index == 0 else "right"
        start, end = segment_interval(segment, half, derivative_side)
        rc = strand == "-"
        seq_pieces.append(seq_source.fetch(chrom, start, end, rc=rc))
        bw_pieces.append(bw_source.fetch(chrom, start, end, rc=rc))
        anchor_pieces.append(anchor_source.fetch(chrom, start, end, rc=rc))
    inputs = np.concatenate(
        [
            np.concatenate(seq_pieces, axis=-1),
            np.concatenate(bw_pieces, axis=-1),
            np.concatenate(anchor_pieces, axis=-1),
        ],
        axis=0,
    ).astype(np.float32)
    if inputs.shape != (6, window_size):
        raise ValueError(f"Unexpected input shape {inputs.shape}")
    return inputs


def add_manual_anchors(
    inputs: np.ndarray, case: dict, window_size: int
) -> list[dict]:
    """Add diagnostic genomic intervals to the stitched binary anchor channel."""
    half = window_size // 2
    added: list[dict] = []
    for anchor_chrom, anchor_start, anchor_end in case.get("manual_anchors", []):
        for segment_index, (chrom, breakpoint, strand) in enumerate(
            (case["left"], case["right"])
        ):
            if chrom != anchor_chrom:
                continue
            derivative_side = "left" if segment_index == 0 else "right"
            segment_start, segment_end = segment_interval(
                (chrom, breakpoint, strand), half, derivative_side
            )
            overlap_start = max(anchor_start, segment_start)
            overlap_end = min(anchor_end, segment_end)
            if overlap_start >= overlap_end:
                continue
            offset = segment_index * half
            if strand == "+":
                derivative_start = offset + overlap_start - segment_start
                derivative_end = offset + overlap_end - segment_start
            else:
                derivative_start = offset + segment_end - overlap_end
                derivative_end = offset + segment_end - overlap_start
            inputs[5, derivative_start:derivative_end] = 1.0
            added.append(
                {
                    "chrom": chrom,
                    "start": overlap_start,
                    "end": overlap_end,
                    "strand": strand,
                    "derivative_start": derivative_start,
                    "derivative_end": derivative_end,
                }
            )
    return added


def build_target(
    case: dict, cool_path: Path, window_size: int, resolution: int
) -> tuple[np.ndarray, list[dict]]:
    half = window_size // 2
    clr = cooler.Cooler(str(cool_path))
    if clr.binsize != resolution:
        raise ValueError(f"{cool_path}: bin size {clr.binsize} != {resolution}")
    regions = []
    for segment_index, (chrom, breakpoint, strand) in enumerate(
        (case["left"], case["right"])
    ):
        edge = nearest_edge(breakpoint, resolution)
        derivative_side = "left" if segment_index == 0 else "right"
        start, end = segment_interval(
            (chrom, edge, strand), half, derivative_side
        )
        regions.append(
            {
                "chrom": chrom,
                "start": start,
                "end": end,
                "strand": strand,
                "edge_minus_breakpoint": edge - breakpoint,
            }
        )
    r0 = regions[0]
    r1 = regions[1]
    q0 = f"{cool_chrom(clr, r0['chrom'])}:{r0['start']}-{r0['end']}"
    q1 = f"{cool_chrom(clr, r1['chrom'])}:{r1['start']}-{r1['end']}"
    selector = clr.matrix(balance=False)
    cis0 = np.asarray(selector.fetch(q0), dtype=np.float32)
    cis1 = np.asarray(selector.fetch(q1), dtype=np.float32)
    cross = np.asarray(selector.fetch(q0, q1), dtype=np.float32)
    if r0["strand"] == "-":
        cis0 = cis0[::-1, ::-1]
        cross = cross[::-1, :]
    if r1["strand"] == "-":
        cis1 = cis1[::-1, ::-1]
        cross = cross[:, ::-1]
    target = np.block([[cis0, cross], [cross.T, cis1]])
    return target, regions


@torch.inference_mode()
def predict_forward(
    model: EpiFoldLightning, inputs: np.ndarray, device: torch.device
) -> np.ndarray:
    value = torch.from_numpy(inputs).unsqueeze(0).to(device)
    if device.type == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            output = model(value)
    else:
        output = model(value)
    if isinstance(output, tuple):
        output = output[0]
    return output[0, 0].float().cpu().numpy().astype(np.float32)


def reverse_complement_input(inputs: np.ndarray) -> np.ndarray:
    """Reverse all tracks and complement the A/C/G/T sequence channels."""
    reverse = np.ascontiguousarray(inputs[:, ::-1])
    reverse[:4] = reverse[[3, 2, 1, 0], :]
    return reverse


def predict(
    model: EpiFoldLightning,
    inputs: np.ndarray,
    device: torch.device,
    rc_ensemble: bool,
) -> np.ndarray:
    forward = predict_forward(model, inputs, device)
    if not rc_ensemble:
        return forward
    reverse = predict_forward(model, reverse_complement_input(inputs), device)
    reverse_in_original_coordinates = np.ascontiguousarray(reverse[::-1, ::-1])
    return ((forward + reverse_in_original_coordinates) / 2).astype(np.float32)


class JunctionDistanceEmbedding(torch.nn.Module):
    """Inference-only relative-distance override for midpoint-crossing pairs."""

    def __init__(
        self,
        base: torch.nn.Embedding,
        alpha: float,
        strength: float,
    ) -> None:
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError("junction_distance_alpha must be in [0, 1]")
        if not 0 <= strength <= 1:
            raise ValueError("junction_distance_strength must be in [0, 1]")
        self.base = base
        self.alpha = alpha
        self.strength = strength

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        native = self.base(distances)
        if self.alpha == 1 or self.strength == 0:
            return native
        n = distances.shape[-1]
        junction = n // 2
        positions = torch.arange(n, device=distances.device)
        left = positions < junction
        cross = torch.logical_xor(left[:, None], left[None, :])
        effective = torch.round(distances.float() * self.alpha).long()
        shortened = self.base(effective)
        adjusted = torch.lerp(native, shortened, self.strength)
        return torch.where(cross.unsqueeze(-1), adjusted, native)


def correlation(func, observed: np.ndarray, predicted: np.ndarray) -> float:
    a = observed.ravel()
    b = predicted.ravel()
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 2 or np.unique(a[valid]).size < 2:
        return float("nan")
    return float(func(a[valid], b[valid]).statistic)


def metrics(observed: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "mse_log2": float(np.mean((predicted - observed) ** 2)),
        "pearson_log2": correlation(pearsonr, observed, predicted),
        "spearman_log2": correlation(spearmanr, observed, predicted),
        "observed_nonzero_fraction": float(np.mean(observed > 0)),
    }


def oriented_gene_bins(region: dict, resolution: int) -> tuple[int, int]:
    if region["strand"] == "+":
        start = (BCL11B[0] - region["start"]) // resolution
        end = (BCL11B[1] - region["start"] + resolution - 1) // resolution
    else:
        start = (region["end"] - BCL11B[1]) // resolution
        end = (region["end"] - BCL11B[0] + resolution - 1) // resolution
    return max(0, start), min(400, end)


def profile_metrics(
    case: dict,
    regions: list[dict],
    cross_raw: np.ndarray,
    cross_prediction_log: np.ndarray,
    resolution: int,
) -> dict:
    prediction_raw = np.maximum(np.exp2(cross_prediction_log) - 1, 0)
    if case["bcl11b_side"] == "left":
        i0, i1 = oriented_gene_bins(regions[0], resolution)
        observed = cross_raw[i0:i1, :].sum(axis=0)
        predicted = prediction_raw[i0:i1, :].sum(axis=0)
        partner = regions[1]
    else:
        j0, j1 = oriented_gene_bins(regions[1], resolution)
        observed = cross_raw[:, j0:j1].sum(axis=1)
        predicted = prediction_raw[:, j0:j1].sum(axis=1)
        partner = regions[0]
    obs_order = np.argsort(observed)[::-1]
    pred_order = np.argsort(predicted)[::-1]
    obs_peak = int(obs_order[0])
    pred_peak = int(pred_order[0])

    def coordinate(index: int) -> int:
        if partner["strand"] == "+":
            return int(partner["start"] + index * resolution)
        return int(partner["end"] - (index + 1) * resolution)

    observed_total = float(observed.sum())
    predicted_total = float(predicted.sum())
    return {
        "profile_pearson": correlation(pearsonr, observed, predicted),
        "profile_spearman": correlation(spearmanr, observed, predicted),
        "experimental_partner_peak": {
            "chrom": partner["chrom"],
            "start": coordinate(obs_peak),
        },
        "predicted_partner_peak": {
            "chrom": partner["chrom"],
            "start": coordinate(pred_peak),
        },
        "peak_distance_bp": abs(obs_peak - pred_peak) * resolution,
        "top10_bin_overlap": int(np.intersect1d(obs_order[:10], pred_order[:10]).size),
        "experimental_raw_contact_sum": observed_total,
        "predicted_raw_contact_sum": predicted_total,
        "predicted_over_experimental_contact_sum": (
            predicted_total / observed_total if observed_total else float("nan")
        ),
    }


def triangle_plot(
    output: Path,
    observed: np.ndarray,
    predicted: np.ndarray,
    model_input: np.ndarray,
    segments: list[dict],
    resolution: int,
    title: str,
    crop_bins: tuple[int, int] | None = None,
) -> None:
    if crop_bins is not None:
        start, end = crop_bins
        observed = observed[start:end, start:end]
        predicted = predicted[start:end, start:end]
    else:
        start, end = 0, observed.shape[0]
    n = observed.shape[0]
    extent_mb = n * resolution / 2_000_000
    edges = np.linspace(-extent_mb, extent_mb, n + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    x = (edges[:, None] + edges[None, :]) / 2
    y = (edges[None, :] - edges[:, None]) / 2
    mask = np.tril(np.ones((n, n), dtype=bool), -1)
    # BigWigFeatureSource(transforms="log") supplies ln(raw + 1).  Invert the
    # saved model channel before binning so the displayed track is raw coverage.
    total_bins = model_input.shape[-1] // resolution
    chip = np.expm1(model_input[4]).reshape(total_bins, resolution).mean(axis=1)[start:end]
    anchors = model_input[5].reshape(total_bins, resolution).max(axis=1)[start:end]
    fig = plt.figure(figsize=(13.2, 7.2), constrained_layout=True)
    grid = fig.add_gridspec(3, 2, height_ratios=(5.0, 1.15, 0.48))
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    track_axes = [fig.add_subplot(grid[1, i]) for i in range(2)]
    anchor_axes = [fig.add_subplot(grid[2, i]) for i in range(2)]
    for axis, matrix, label in (
        (axes[0], observed, "Experimental H3K27ac HiChIP"),
        (axes[1], predicted, "EpiFold prediction"),
    ):
        positive = matrix[matrix > 0]
        vmax = float(np.percentile(positive, 99.5)) if positive.size else 1.0
        image = axis.pcolormesh(
            x, y, np.ma.array(matrix, mask=mask), cmap="Reds", vmin=0,
            vmax=vmax, shading="flat", rasterized=True,
        )
        axis.axvline(0, color="#D89000", linestyle="--", linewidth=1)
        axis.set(xlim=(-extent_mb, extent_mb), ylim=(0, extent_mb), xlabel="derivative coordinate (Mb)",
                 ylabel="half contact separation (Mb)")
        axis.set_aspect("equal")
        axis.tick_params(axis="x", labelbottom=False)
        axis.set_title(f"{label}\nindependent scale 0–{vmax:.2f}")
        fig.colorbar(image, ax=axis, shrink=0.72, label="log2(count + 1)")
    chip_vmax = max(float(np.percentile(chip, 99.8)) * 1.12, 1e-3)
    segment_labels = [
        f"{segment['chrom']} ({segment['strand']})" for segment in segments
    ]
    for track, anchor_axis in zip(track_axes, anchor_axes):
        track.fill_between(centers, chip, color="#1464A0", alpha=0.88, linewidth=0)
        track.plot(centers, chip, color="#0A416B", linewidth=0.45)
        track.axvline(0, color="#D89000", linestyle="--", linewidth=1)
        track.set(xlim=(-extent_mb, extent_mb), ylim=(0, chip_vmax),
                  ylabel="H3K27ac\nraw coverage")
        track.tick_params(axis="x", labelbottom=False)
        track.spines[["top", "right"]].set_visible(False)
        track.text(-extent_mb * 0.98, chip_vmax * 0.92, segment_labels[0], ha="left", va="top", fontsize=8)
        track.text(extent_mb * 0.98, chip_vmax * 0.92, segment_labels[1], ha="right", va="top", fontsize=8)
        anchor_axis.fill_between(centers, 0, anchors, step="mid", color="#E69F00", alpha=0.9)
        anchor_axis.axvline(0, color="#D89000", linestyle="--", linewidth=1)
        anchor_axis.set(
            xlim=(-extent_mb, extent_mb), ylim=(0, 1.05), yticks=(0, 1),
            xlabel="derivative coordinate relative to junction (Mb)",
            ylabel="loop\nanchor",
        )
        anchor_axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.savefig(output, dpi=220)
    fig.savefig(output.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.window_size != 4_000_000 or args.resolution != 5_000:
        raise ValueError("This checkpoint requires a 4-Mb/5-kb configuration")
    names = [x.strip() for x in args.cases.split(",") if x.strip()]
    unknown = set(names) - set(CASES)
    if unknown:
        raise ValueError(f"Unknown cases: {sorted(unknown)}")
    data_root = Path(args.data_root)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = EpiFoldLightning.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.to(device).eval().freeze()
    if args.junction_distance_alpha != 1.0 or args.junction_distance_strength != 1.0:
        rel_pos_emb = model.model.rel_pos_emb
        if not isinstance(rel_pos_emb, torch.nn.Embedding):
            raise ValueError("Checkpoint does not expose a standard relative-distance embedding")
        model.model.rel_pos_emb = JunctionDistanceEmbedding(
            rel_pos_emb,
            args.junction_distance_alpha,
            args.junction_distance_strength,
        )
    summary = []
    for name in names:
        case = dict(CASES[name])
        if args.left_breakpoint_offset_bp:
            chrom, breakpoint, strand = case["left"]
            case["left"] = (
                chrom,
                breakpoint + args.left_breakpoint_offset_bp,
                strand,
            )
            case["junction_note"] = (
                f"{case['junction_note']}; first-segment endpoint offset "
                f"{args.left_breakpoint_offset_bp:+d} bp for sensitivity view"
            )
        if args.right_strand_override is not None:
            chrom, breakpoint, _ = case["right"]
            case["right"] = (chrom, breakpoint, args.right_strand_override)
        if args.right_breakpoint_offset_bp:
            chrom, breakpoint, strand = case["right"]
            case["right"] = (
                chrom,
                breakpoint + args.right_breakpoint_offset_bp,
                strand,
            )
            case["junction_note"] = (
                f"{case['junction_note']}; second-segment endpoint offset "
                f"{args.right_breakpoint_offset_bp:+d} bp for sensitivity view"
            )
        sample_dir = data_root / case["accession"]
        case_output = output_root / name
        case_output.mkdir(parents=True, exist_ok=True)
        inputs = build_input(
            case,
            sample_dir / case["bw"],
            sample_dir / case["anchor_bw"],
            args.window_size,
        )
        manual_anchors = (
            add_manual_anchors(inputs, case, args.window_size)
            if args.manual_anchors
            else []
        )
        target_raw, regions = build_target(
            case, sample_dir / case["cool"], args.window_size, args.resolution
        )
        target_log = np.log2(target_raw + 1).astype(np.float32)
        prediction = predict(model, inputs, device, args.rc_ensemble)
        half = prediction.shape[0] // 2
        cross_target = target_log[:half, half:]
        cross_prediction = prediction[:half, half:]
        result = {
            "sample": name,
            "accession": case["accession"],
            "sv": case["sv"],
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "chip_signal_transform": "log",
            "loop_anchor_channel": str((sample_dir / case["anchor_bw"]).resolve()),
            "manual_anchors": manual_anchors,
            "reverse_complement_ensemble": args.rc_ensemble,
            "junction_distance_override": {
                "alpha": args.junction_distance_alpha,
                "strength": args.junction_distance_strength,
            },
            "junction": case["junction_note"],
            "segments": regions,
            "whole_matrix": metrics(target_log, prediction),
            "cross_junction": metrics(cross_target, cross_prediction),
            "bcl11b_partner_profile": profile_metrics(
                case,
                regions,
                target_raw[:half, half:],
                cross_prediction,
                args.resolution,
            ),
        }
        np.savez_compressed(
            case_output / "prediction.npz",
            derivative_input=inputs,
            experimental_raw=target_raw,
            experimental_log2=target_log,
            prediction_log2=prediction,
        )
        triangle_plot(
            case_output / "triangle_experiment_vs_prediction.png",
            target_log,
            prediction,
            inputs,
            regions,
            args.resolution,
            f"{name} | {case['sv']}",
        )
        triangle_plot(
            case_output / "triangle_junction_2mb_with_tracks.png",
            target_log,
            prediction,
            inputs,
            regions,
            args.resolution,
            f"{name} | {case['sv']} | junction ±1 Mb",
            crop_bins=(200, 600),
        )
        with (case_output / "metrics.json").open("w") as handle:
            json.dump(result, handle, indent=2)
        summary.append(result)
        print(json.dumps(result, indent=2), flush=True)
    with (output_root / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
