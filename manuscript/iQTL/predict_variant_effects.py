#!/usr/bin/env python3
"""Score REF/ALT sequence effects on published CD4 loop-QTL phenotypes."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from epifold.data.sources import SequenceFeatureSource
from epifold.lighting import EpiFoldLightning
from epifold.utils import HG38_CHROM_SIZES


BASE_TO_CHANNEL = {"A": 0, "C": 1, "G": 2, "T": 3}
COMPLEMENT_CHANNELS = [3, 2, 1, 0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qtl", required=True)
    parser.add_argument("--alleles", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--chroms", default="chr11,chr12")
    parser.add_argument("--rsids", default=None, help="Optional comma-separated variant IDs")
    parser.add_argument("--fdr", type=float, default=0.1)
    parser.add_argument("--window_size", type=int, default=4_000_000)
    parser.add_argument("--resolution", type=int, default=5_000)
    parser.add_argument("--patch_bins", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--no_rc_ensemble", action="store_true")
    parser.add_argument("--plot_rsids", default="rs4409785")
    return parser.parse_args()


def choose_window(row: pd.Series, window_size: int, resolution: int) -> tuple[int, int]:
    left = min(int(row.var_from) - 1, int(row.phe_from) - 1)
    right = max(int(row.var_to), int(row.phe_to))
    if right - left > window_size:
        raise ValueError(f"variant/loop span {right-left:,} exceeds window {window_size:,}")
    center = (left + right) // 2
    start = ((center - window_size // 2) // resolution) * resolution
    chrom_size = HG38_CHROM_SIZES[row.var_chr]
    start = max(0, min(start, chrom_size - window_size))
    start = (start // resolution) * resolution
    return start, start + window_size


def mutate_sequence(sequence: np.ndarray, offset: int, ref: str, alt: str) -> np.ndarray:
    if ref not in BASE_TO_CHANNEL or alt not in BASE_TO_CHANNEL:
        raise ValueError(f"Only canonical SNVs are supported: {ref}>{alt}")
    observed = "ACGT"[int(sequence[:, offset].argmax())]
    if sequence[:, offset].sum() != 1 or observed != ref:
        raise ValueError(f"Reference mismatch at sequence offset {offset}: {observed} != {ref}")
    mutated = sequence.copy()
    mutated[:, offset] = 0
    mutated[BASE_TO_CHANNEL[alt], offset] = 1
    return mutated


@torch.inference_mode()
def predict_pair(
    model: EpiFoldLightning,
    ref: np.ndarray,
    alt: np.ndarray,
    device: torch.device,
    rc_ensemble: bool,
) -> tuple[np.ndarray, np.ndarray]:
    batch = torch.from_numpy(np.stack([ref, alt])).float().to(device)
    pred = model(batch)
    if isinstance(pred, tuple):
        pred = pred[0]
    pred = pred.float()
    if rc_ensemble:
        rc = batch[:, COMPLEMENT_CHANNELS].flip(-1)
        pred_rc = model(rc)
        if isinstance(pred_rc, tuple):
            pred_rc = pred_rc[0]
        pred = (pred + pred_rc.float().flip((-1, -2))) / 2
    values = pred[:, 0].cpu().numpy()
    return values[0], values[1]


def loop_patch_score(
    prediction: np.ndarray,
    anchor1_1based: int,
    anchor2_1based: int,
    window_start: int,
    resolution: int,
    patch_bins: int,
) -> tuple[float, float, int, int]:
    i = (anchor1_1based - 1 - window_start) // resolution
    j = (anchor2_1based - 1 - window_start) // resolution
    half = patch_bins // 2
    if min(i, j) < half or i + half >= prediction.shape[0] or j + half >= prediction.shape[1]:
        raise ValueError("loop patch falls outside prediction window")
    patch = prediction[i - half : i + half + 1, j - half : j + half + 1]
    raw_patch = np.maximum(np.exp2(patch) - 1, 0)
    raw_sum = float(raw_patch.sum())
    return float(np.log2(raw_sum + 1)), raw_sum, int(i), int(j)


def plot_effect(
    ref_pred: np.ndarray,
    alt_pred: np.ndarray,
    row: dict,
    output: Path,
) -> None:
    """Plot the complete 4-Mb intra-chromosomal prediction matrices."""
    ref = ref_pred
    alt = alt_pred
    delta = alt - ref
    combined = np.concatenate([ref.ravel(), alt.ravel()])
    vmin, vmax = (float(x) for x in np.nanpercentile(combined, [1, 99.5]))
    dmax = float(max(np.nanpercentile(np.abs(delta), 99.5), 1e-8))
    start_mb = float(row["window_start"]) / 1e6
    end_mb = float(row["window_end"]) / 1e6
    extent = [start_mb, end_mb, start_mb, end_mb]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5), constrained_layout=True)
    im0 = axes[0].imshow(
        ref, cmap="YlOrRd", vmin=vmin, vmax=vmax, origin="lower",
        extent=extent, interpolation="nearest", rasterized=True,
    )
    axes[0].set_title("REF prediction")
    axes[1].imshow(
        alt, cmap="YlOrRd", vmin=vmin, vmax=vmax, origin="lower",
        extent=extent, interpolation="nearest", rasterized=True,
    )
    axes[1].set_title("ALT prediction")
    im2 = axes[2].imshow(
        delta, cmap="coolwarm", vmin=-dmax, vmax=dmax, origin="lower",
        extent=extent, interpolation="nearest", rasterized=True,
    )
    axes[2].set_title("ALT - REF")
    snp_mb = float(row["var_from"]) / 1e6
    anchor1_mb = float(row["phe_from"]) / 1e6
    anchor2_mb = float(row["phe_to"]) / 1e6
    for ax in axes:
        ax.axvline(snp_mb, color="#00BFC4", linestyle="--", linewidth=0.8)
        ax.axhline(snp_mb, color="#00BFC4", linestyle="--", linewidth=0.8)
        ax.scatter(
            [anchor2_mb], [anchor1_mb], s=42, facecolors="none",
            edgecolors="black", linewidths=1.2,
        )
        ax.set_xlabel(f"{row['phe_chr']} position (Mb)")
        ax.set_aspect("equal")
    axes[0].set_ylabel(f"{row['phe_chr']} position (Mb)")
    fig.colorbar(im0, ax=axes[:2], shrink=0.8, label="predicted log2(count + 1)")
    fig.colorbar(im2, ax=axes[2], shrink=0.8, label="prediction delta")
    fig.suptitle(
        f"Complete 4-Mb intra prediction | {row['var_id']} {row['ref']}>{row['alt']} | "
        f"cyan=SNP, black circle=reported loop"
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)
    np.savez_compressed(
        output.with_suffix(".npz"),
        ref_prediction=ref_pred.astype(np.float32),
        alt_prediction=alt_pred.astype(np.float32),
        delta=delta.astype(np.float32),
        window_start=int(row["window_start"]),
        window_end=int(row["window_end"]),
    )


def main() -> None:
    args = parse_args()
    if args.patch_bins < 1 or args.patch_bins % 2 == 0:
        raise ValueError("--patch_bins must be a positive odd integer")
    chroms = {x.strip() for x in args.chroms.split(",") if x.strip()}
    plot_rsids = {x.strip() for x in args.plot_rsids.split(",") if x.strip()}
    output_dir = Path(args.output_dir)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    qtl = pd.read_csv(args.qtl, sep=r"\s+")
    alleles = pd.read_csv(args.alleles, sep="\t")
    qtl = qtl[(qtl["FDR"] < args.fdr) & qtl["phe_chr"].isin(chroms)].copy()
    if args.rsids:
        rsids = {x.strip() for x in args.rsids.split(",") if x.strip()}
        qtl = qtl[qtl["var_id"].isin(rsids)]
    qtl = qtl.merge(alleles[alleles["status"] == "ok"], on=["var_id", "var_chr"])
    qtl = qtl.sort_values(["FDR", "phe_chr", "phe_from"]).reset_index(drop=True)

    device = torch.device(args.device)
    model = EpiFoldLightning.load_from_checkpoint(args.checkpoint, map_location="cpu")
    model.to(device).eval()
    source = SequenceFeatureSource(genome="hg38")
    rows = []
    for index, qtl_row in qtl.iterrows():
        result = qtl_row.to_dict()
        try:
            start, end = choose_window(qtl_row, args.window_size, args.resolution)
            sequence = source.fetch(qtl_row.var_chr, start, end, rc=False).astype(np.float32)
            offset = int(qtl_row.var_from) - 1 - start
            alt_sequence = mutate_sequence(sequence, offset, qtl_row.ref, qtl_row.alt)
            ref_pred, alt_pred = predict_pair(
                model, sequence, alt_sequence, device, not args.no_rc_ensemble
            )
            ref_score, ref_raw_sum, i, j = loop_patch_score(
                ref_pred, int(qtl_row.phe_from), int(qtl_row.phe_to),
                start, args.resolution, args.patch_bins,
            )
            alt_score, alt_raw_sum, _, _ = loop_patch_score(
                alt_pred, int(qtl_row.phe_from), int(qtl_row.phe_to),
                start, args.resolution, args.patch_bins,
            )
            result.update(
                window_start=start,
                window_end=end,
                ref_loop_score=ref_score,
                alt_loop_score=alt_score,
                predicted_delta=alt_score - ref_score,
                ref_predicted_raw_sum=ref_raw_sum,
                alt_predicted_raw_sum=alt_raw_sum,
                direction_match=int(np.sign(alt_score - ref_score) == np.sign(qtl_row.slope)),
                status="ok",
            )
            if qtl_row.var_id in plot_rsids:
                name = f"{qtl_row.var_id}_phe{qtl_row.phe_id}_{qtl_row.phe_chr}.png"
                plot_effect(ref_pred, alt_pred, result, plot_dir / name)
        except Exception as exc:
            result.update(status=f"error:{type(exc).__name__}:{exc}")
        rows.append(result)
        print(
            f"[{index+1}/{len(qtl)}] {qtl_row.var_id} phe={qtl_row.phe_id}: "
            f"{result['status']}",
            flush=True,
        )

    results = pd.DataFrame(rows)
    output_csv = output_dir / "variant_effects.csv"
    results.to_csv(output_csv, index=False)
    valid = results[results["status"] == "ok"]
    summary = {
        "n_qtls": int(len(results)),
        "n_scored": int(len(valid)),
        "n_unique_variants": int(valid["var_id"].nunique()),
        "direction_matches": int(valid["direction_match"].sum()),
        "direction_accuracy": float(valid["direction_match"].mean()) if len(valid) else math.nan,
        "pearson_delta_slope": float(valid["predicted_delta"].corr(valid["slope"], method="pearson")) if len(valid) > 1 else math.nan,
        "spearman_delta_slope": float(valid["predicted_delta"].corr(valid["slope"], method="spearman")) if len(valid) > 1 else math.nan,
    }
    pd.Series(summary).to_json(output_dir / "summary.json", indent=2)
    print(pd.Series(summary).to_string())
    print(f"Wrote {output_csv}")


if __name__ == "__main__":
    main()
