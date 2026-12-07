"""Reproduce the design of Akita Figure 4 with an EpiFold sequence model.

For each locus, this script mutates every base in a short central interval to
the three non-reference alleles.  The disruption score matches the Akita
implementation: log1p of the L2 distance between the mutant and reference
predicted contact maps, after averaging the HFF and H1ESC predictions.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logomaker
import numpy as np
import pandas as pd
from pyfaidx import Fasta
import torch

from epifold.lighting import EpiFoldLightning


BASES = "ACGT"
BASE_COLORS = {"A": "#2ca02c", "C": "#1f77b4", "G": "#f2a900", "T": "#d62728"}
DEFAULT_CHECKPOINT = Path(
    "tmp/akita/models/epifold_sequence_1m/lightning_logs/checkpoints/"
    "epoch=50-step=38250-val_loss=0.6315-val_pearson=0.6054.ckpt"
)
DEFAULT_FASTA = Path("/gpfs/home/bme4234/.local/share/genomes/hg38/hg38.fa")


@dataclass(frozen=True)
class Locus:
    name: str
    chrom: str
    center0: int
    note: str
    fixed_alt_pos0: int | None = None
    fixed_alt: str | None = None
    motif_start0: int | None = None
    motif_end0: int | None = None


# chr12 is an HFF/H1ESC CTCF ChIP-seq-supported motif on a held-out test
# chromosome.  The chr7 variant is the hg38 eQTL highlighted in Akita Fig. 4g.
DEFAULT_LOCI = (
    Locus(
        name="heldout_chr12_CTCF",
        chrom="chr12",
        center0=122_054_497,
        note="CTCF motif; EpiFold test chromosome",
        motif_start0=122_054_488,
        motif_end0=122_054_507,
    ),
    Locus(
        name="akita_Fig4g_eQTL",
        chrom="chr7",
        center0=5_898_573,
        note="Akita Fig. 4g eQTL (CCZ1)",
        fixed_alt_pos0=5_898_573,
        fixed_alt="T",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manuscript/benchmark/akita/results/figure4_epifold"),
    )
    parser.add_argument("--scan-length", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--precision", choices=("fp32", "bf16"), default="bf16"
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Reuse the per-locus NPZ files in --output-dir without inference.",
    )
    return parser.parse_args()


def fetch_one_hot(fasta: Fasta, chrom: str, start: int, end: int) -> tuple[np.ndarray, str]:
    sequence = str(fasta[chrom][start:end]).upper()
    if len(sequence) != end - start:
        raise ValueError(f"Could not fetch complete interval {chrom}:{start}-{end}")
    one_hot = np.zeros((4, len(sequence)), dtype=np.float32)
    for base_index, base in enumerate(BASES):
        one_hot[base_index, np.frombuffer(sequence.encode(), dtype="S1") == base.encode()] = 1
    return one_hot, sequence


def predict(model: EpiFoldLightning, batch: torch.Tensor, precision: str) -> torch.Tensor:
    use_bf16 = precision == "bf16" and batch.device.type == "cuda"
    with torch.inference_mode(), torch.autocast(
        device_type=batch.device.type,
        dtype=torch.bfloat16,
        enabled=use_bf16,
    ):
        prediction = model(batch)
    return prediction.float()


def run_locus(
    model: EpiFoldLightning,
    fasta: Fasta,
    locus: Locus,
    input_length: int,
    crop_bins: int,
    resolution: int,
    scan_length: int,
    batch_size: int,
    device: torch.device,
    precision: str,
) -> dict[str, object]:
    if scan_length % 2:
        raise ValueError("--scan-length must be even")
    window_start = locus.center0 - input_length // 2
    window_end = window_start + input_length
    reference, sequence = fetch_one_hot(fasta, locus.chrom, window_start, window_end)
    scan_start0 = locus.center0 - scan_length // 2
    scan_end0 = scan_start0 + scan_length
    scan_offset = scan_start0 - window_start
    scan_sequence = sequence[scan_offset : scan_offset + scan_length]

    ref_tensor = torch.from_numpy(reference).unsqueeze(0).to(device)
    ref_prediction = predict(model, ref_tensor, precision)[0]
    n_tasks, matrix_size, matrix_size2 = ref_prediction.shape
    if matrix_size != matrix_size2:
        raise ValueError(f"Expected square predictions, got {tuple(ref_prediction.shape)}")

    scores = np.zeros((scan_length, 4), dtype=np.float32)
    task_scores = np.zeros((scan_length, 4, n_tasks), dtype=np.float32)
    mutation_specs: list[tuple[int, int]] = []
    for position, ref_base in enumerate(scan_sequence):
        if ref_base not in BASES:
            continue
        for alt_index, alt_base in enumerate(BASES):
            if alt_base != ref_base:
                mutation_specs.append((position, alt_index))

    strongest: tuple[float, int, int, torch.Tensor] | None = None
    fixed_prediction: torch.Tensor | None = None
    fixed_score: float | None = None
    for batch_start in range(0, len(mutation_specs), batch_size):
        specs = mutation_specs[batch_start : batch_start + batch_size]
        mutant_batch = ref_tensor.repeat(len(specs), 1, 1)
        for row, (position, alt_index) in enumerate(specs):
            sequence_index = scan_offset + position
            mutant_batch[row, :, sequence_index] = 0
            mutant_batch[row, alt_index, sequence_index] = 1
        mutant_predictions = predict(model, mutant_batch, precision)
        mean_delta = mutant_predictions.mean(dim=1) - ref_prediction.mean(dim=0)
        batch_scores = torch.log1p(torch.linalg.vector_norm(mean_delta, dim=(1, 2)))
        per_task = torch.log1p(
            torch.linalg.vector_norm(
                mutant_predictions - ref_prediction.unsqueeze(0), dim=(2, 3)
            )
        )
        for row, (position, alt_index) in enumerate(specs):
            score = float(batch_scores[row].cpu())
            scores[position, alt_index] = score
            task_scores[position, alt_index] = per_task[row].cpu().numpy()
            genomic_pos0 = scan_start0 + position
            if strongest is None or score > strongest[0]:
                strongest = (score, position, alt_index, mutant_predictions[row].cpu())
            if (
                locus.fixed_alt_pos0 == genomic_pos0
                and locus.fixed_alt == BASES[alt_index]
            ):
                fixed_prediction = mutant_predictions[row].cpu()
                fixed_score = score

    if strongest is None:
        raise RuntimeError(f"No valid mutations generated for {locus.name}")
    if locus.fixed_alt_pos0 is not None:
        if fixed_prediction is None:
            raise ValueError(f"Requested fixed variant was not generated for {locus.name}")
        chosen_prediction = fixed_prediction
        chosen_pos0 = locus.fixed_alt_pos0
        chosen_alt = locus.fixed_alt
        chosen_score = fixed_score
    else:
        chosen_score, chosen_position, chosen_alt_index, chosen_prediction = strongest
        chosen_pos0 = scan_start0 + chosen_position
        chosen_alt = BASES[chosen_alt_index]

    chosen_ref = sequence[chosen_pos0 - window_start]
    map_start0 = window_start + crop_bins * resolution
    map_end0 = map_start0 + matrix_size * resolution
    return {
        "locus": locus,
        "sequence": scan_sequence,
        "scan_start0": scan_start0,
        "scan_end0": scan_end0,
        "scores": scores,
        "task_scores": task_scores,
        "ref_prediction": ref_prediction.cpu().numpy(),
        "alt_prediction": chosen_prediction.numpy(),
        "chosen_pos0": chosen_pos0,
        "chosen_ref": chosen_ref,
        "chosen_alt": chosen_alt,
        "chosen_score": float(chosen_score),
        "map_start0": map_start0,
        "map_end0": map_end0,
    }


def plot_results(results: list[dict[str, object]], output_path: Path) -> None:
    figure = plt.figure(figsize=(15.8, 7.8))
    grid = figure.add_gridspec(
        len(results),
        4,
        width_ratios=(1.55, 1, 1, 1),
        left=0.055,
        right=0.95,
        bottom=0.12,
        top=0.88,
        wspace=0.34,
        hspace=0.48,
    )
    panel_letters = iter("abcdefgh")
    prediction_image = None
    for row, result in enumerate(results):
        locus = result["locus"]
        assert isinstance(locus, Locus)
        scores = np.asarray(result["scores"])
        sequence = str(result["sequence"])
        scan_start0 = int(result["scan_start0"])
        x = np.arange(len(sequence))

        saturation_grid = grid[row, 0].subgridspec(2, 1, height_ratios=(1, 2), hspace=0.05)
        score_ax = figure.add_subplot(saturation_grid[0])
        heat_ax = figure.add_subplot(saturation_grid[1], sharex=score_ax)
        max_score = scores.max(axis=1)
        if locus.motif_start0 is not None:
            # Akita-style sequence logo: draw the reference base at every
            # position, scaled by the strongest of its three substitutions.
            logo_matrix = np.zeros((len(sequence), 4), dtype=np.float32)
            for position, base in enumerate(sequence):
                if base in BASES:
                    logo_matrix[position, BASES.index(base)] = max_score[position]
            logomaker.Logo(
                pd.DataFrame(logo_matrix, columns=list(BASES)),
                ax=score_ax,
                color_scheme=BASE_COLORS,
                shade_below=0,
                fade_below=0,
            )
            score_ax.set_ylim(0, max(float(max_score.max()) * 1.05, 1e-3))
            if locus.motif_end0 is not None:
                score_ax.axvspan(
                    locus.motif_start0 - scan_start0 - 0.5,
                    locus.motif_end0 - scan_start0 - 0.5,
                    facecolor="#d62728",
                    alpha=0.07,
                    linewidth=0,
                    zorder=-1,
                )
        else:
            score_ax.plot(x, max_score, color="#343a40", linewidth=1.0)
            for i, base in enumerate(sequence):
                if max_score[i] > np.quantile(max_score, 0.94):
                    score_ax.text(
                        i,
                        max_score[i],
                        base,
                        color=BASE_COLORS.get(base, "black"),
                        fontsize=6,
                        ha="center",
                        va="bottom",
                    )
        score_ax.set_ylabel("max\nscore", fontsize=8)
        score_ax.tick_params(axis="x", labelbottom=False)
        score_ax.spines[["top", "right"]].set_visible(False)
        score_ax.text(-0.12, 1.12, next(panel_letters), transform=score_ax.transAxes,
                      fontsize=12, fontweight="bold", va="top")
        score_ax.set_title(
            f"{locus.chrom}:{scan_start0 + 1:,}-{int(result['scan_end0']):,}  |  {locus.note}",
            fontsize=10,
            loc="left",
        )
        heatmap_image = heat_ax.imshow(
            scores.T,
            cmap="Blues",
            aspect="auto",
            origin="upper",
            interpolation="nearest",
            vmin=0,
        )
        heat_ax.set_yticks(range(4), list(BASES))
        heat_ax.set_ylabel("ALT")
        ticks = np.linspace(0, len(sequence) - 1, 5, dtype=int)
        heat_ax.set_xticks(ticks, [f"{scan_start0 + t + 1:,}" for t in ticks], rotation=20)
        heat_ax.set_xlabel(f"{locus.chrom} position (hg38)")
        chosen_x = int(result["chosen_pos0"]) - scan_start0
        heat_ax.axvline(chosen_x, color="#e6550d", linewidth=1.0)
        saturation_cax = heat_ax.inset_axes([0.965, 0.05, 0.018, 0.90])
        figure.colorbar(
            heatmap_image,
            cax=saturation_cax,
        )
        saturation_cax.tick_params(labelsize=7, length=2)

        ref_map = np.asarray(result["ref_prediction"]).mean(axis=0)
        alt_map = np.asarray(result["alt_prediction"]).mean(axis=0)
        delta = alt_map - ref_map
        extent = (
            int(result["map_start0"]) / 1e6,
            int(result["map_end0"]) / 1e6,
            int(result["map_end0"]) / 1e6,
            int(result["map_start0"]) / 1e6,
        )
        for column, (matrix, title) in enumerate(
            (
                (ref_map, "REF prediction"),
                (alt_map, "ALT prediction"),
                (delta, "ALT − REF"),
            ),
            start=1,
        ):
            ax = figure.add_subplot(grid[row, column])
            if column < 3:
                image = ax.imshow(
                    matrix,
                    cmap="RdBu_r",
                    vmin=-2,
                    vmax=2,
                    extent=extent,
                    interpolation="nearest",
                )
                prediction_image = image
            else:
                limit = max(float(np.quantile(np.abs(delta), 0.997)), 1e-6)
                image = ax.imshow(
                    matrix,
                    cmap="RdBu_r",
                    vmin=-limit,
                    vmax=limit,
                    extent=extent,
                    interpolation="nearest",
                )
                delta_cax = ax.inset_axes([1.025, 0, 0.035, 1])
                figure.colorbar(image, cax=delta_cax, label="prediction delta")
            if column == 2:
                pos1 = int(result["chosen_pos0"]) + 1
                title = (
                    f"{title}\n{locus.chrom}:{pos1:,} "
                    f"{result['chosen_ref']}>{result['chosen_alt']}; "
                    f"score={float(result['chosen_score']):.3f}"
                )
            ax.set_title(title, fontsize=9.5)
            ax.set_xlabel(f"{locus.chrom} (Mb)")
            if column == 1:
                ax.set_ylabel(f"{locus.chrom} (Mb)")
            else:
                ax.tick_params(axis="y", labelleft=False)
            ax.text(-0.15, 1.10, next(panel_letters), transform=ax.transAxes,
                    fontsize=12, fontweight="bold", va="top")
    if prediction_image is not None:
        prediction_cax = figure.add_axes([0.46, 0.045, 0.20, 0.018])
        figure.colorbar(
            prediction_image,
            cax=prediction_cax,
            orientation="horizontal",
            label="predicted contact (Akita scale)",
        )
    figure.suptitle(
        "EpiFold sequence-only in silico saturation mutagenesis\n"
        "contact maps are the mean prediction across HFF and H1ESC",
        fontsize=13,
    )
    figure.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def plot_ctcf_only(result: dict[str, object], output_path: Path) -> None:
    """Plot the held-out CTCF example with panel a above panels b--d."""
    locus = result["locus"]
    assert isinstance(locus, Locus)
    scores = np.asarray(result["scores"])
    sequence = str(result["sequence"])
    scan_start0 = int(result["scan_start0"])
    max_score = scores.max(axis=1)

    figure = plt.figure(figsize=(13.8, 8.8))
    grid = figure.add_gridspec(
        2,
        3,
        height_ratios=(1.05, 1),
        left=0.075,
        right=0.94,
        bottom=0.12,
        top=0.90,
        wspace=0.30,
        hspace=0.50,
    )

    # Panel a: full 200-bp score-scaled sequence logo and ISM heatmap.
    saturation_grid = grid[0, :].subgridspec(
        2, 1, height_ratios=(1, 1.15), hspace=0.06
    )
    logo_ax = figure.add_subplot(saturation_grid[0])
    heat_ax = figure.add_subplot(saturation_grid[1], sharex=logo_ax)
    logo_matrix = np.zeros((len(sequence), 4), dtype=np.float32)
    for position, base in enumerate(sequence):
        if base in BASES:
            logo_matrix[position, BASES.index(base)] = max_score[position]
    logomaker.Logo(
        pd.DataFrame(logo_matrix, columns=list(BASES)),
        ax=logo_ax,
        color_scheme=BASE_COLORS,
        shade_below=0,
        fade_below=0,
    )
    logo_ax.set_ylim(0, max(float(max_score.max()) * 1.05, 1e-3))
    logo_ax.set_ylabel("max score")
    logo_ax.tick_params(axis="x", labelbottom=False)
    logo_ax.spines[["top", "right"]].set_visible(False)
    logo_ax.text(
        -0.055,
        1.08,
        "a",
        transform=logo_ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
    )
    logo_ax.set_title(
        f"{locus.chrom}:{scan_start0 + 1:,}-{int(result['scan_end0']):,}  |  "
        "CTCF motif on an EpiFold test chromosome",
        fontsize=11,
        loc="left",
    )
    if locus.motif_start0 is not None and locus.motif_end0 is not None:
        motif_left = locus.motif_start0 - scan_start0 - 0.5
        motif_right = locus.motif_end0 - scan_start0 - 0.5
        logo_ax.axvspan(
            motif_left,
            motif_right,
            facecolor="#d62728",
            alpha=0.07,
            linewidth=0,
            zorder=-1,
        )

    saturation_image = heat_ax.imshow(
        scores.T,
        cmap="Blues",
        aspect="auto",
        origin="upper",
        interpolation="nearest",
        vmin=0,
    )
    heat_ax.set_yticks(range(4), list(BASES))
    heat_ax.set_ylabel("ALT")
    ticks = np.linspace(0, len(sequence) - 1, 9, dtype=int)
    heat_ax.set_xticks(
        ticks,
        [f"{scan_start0 + tick + 1:,}" for tick in ticks],
        rotation=20,
    )
    heat_ax.set_xlabel(f"{locus.chrom} position (hg38)")
    chosen_x = int(result["chosen_pos0"]) - scan_start0
    heat_ax.axvline(chosen_x, color="#e6550d", linewidth=1.1)
    saturation_cax = heat_ax.inset_axes([1.012, 0, 0.012, 1])
    figure.colorbar(
        saturation_image,
        cax=saturation_cax,
        label="log(1 + L2 disruption)",
    )

    # Panels b--d: complete predicted maps and the single-base effect.
    ref_map = np.asarray(result["ref_prediction"]).mean(axis=0)
    alt_map = np.asarray(result["alt_prediction"]).mean(axis=0)
    delta = alt_map - ref_map
    extent = (
        int(result["map_start0"]) / 1e6,
        int(result["map_end0"]) / 1e6,
        int(result["map_end0"]) / 1e6,
        int(result["map_start0"]) / 1e6,
    )
    prediction_image = None
    for column, (matrix, title, letter) in enumerate(
        (
            (ref_map, "REF prediction", "b"),
            (alt_map, "ALT prediction", "c"),
            (delta, "ALT − REF", "d"),
        )
    ):
        ax = figure.add_subplot(grid[1, column])
        if column < 2:
            image = ax.imshow(
                matrix,
                cmap="RdBu_r",
                vmin=-2,
                vmax=2,
                extent=extent,
                interpolation="nearest",
            )
            prediction_image = image
        else:
            limit = max(float(np.quantile(np.abs(delta), 0.997)), 1e-6)
            image = ax.imshow(
                matrix,
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
                extent=extent,
                interpolation="nearest",
            )
            delta_cax = ax.inset_axes([1.025, 0, 0.035, 1])
            figure.colorbar(image, cax=delta_cax, label="prediction delta")
        if column == 1:
            pos1 = int(result["chosen_pos0"]) + 1
            title = (
                f"{title}\n{locus.chrom}:{pos1:,} "
                f"{result['chosen_ref']}>{result['chosen_alt']}; "
                f"score={float(result['chosen_score']):.3f}"
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"{locus.chrom} (Mb)")
        if column == 0:
            ax.set_ylabel(f"{locus.chrom} (Mb)")
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.text(
            -0.14,
            1.08,
            letter,
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            va="top",
        )

    if prediction_image is not None:
        prediction_cax = figure.add_axes([0.26, 0.045, 0.32, 0.018])
        figure.colorbar(
            prediction_image,
            cax=prediction_cax,
            orientation="horizontal",
            label="predicted contact (Akita scale)",
        )
    figure.suptitle(
        "EpiFold sequence-only saturation mutagenesis at a held-out CTCF site\n"
        "contact maps are the mean prediction across HFF and H1ESC",
        fontsize=13,
    )
    figure.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(output_path.with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    if args.plot_only:
        for locus in DEFAULT_LOCI:
            archive_path = args.output_dir / f"{locus.name}.npz"
            with np.load(archive_path) as archive:
                result = {key: archive[key] for key in archive.files}
            result.update(
                {
                    "locus": locus,
                    "sequence": str(result["sequence"].item()),
                    "chosen_ref": str(result["chosen_ref"].item()),
                    "chosen_alt": str(result["chosen_alt"].item()),
                }
            )
            results.append(result)
    else:
        device = torch.device(args.device)
        checkpoint_data = torch.load(
            args.checkpoint, map_location="cpu", weights_only=False
        )
        hparams = checkpoint_data["hyper_parameters"]
        model_params = hparams["model_params"]
        data_params = hparams["data_params"]
        input_length = int(model_params["input_seq_len"])
        crop_bins = int(model_params.get("target_crop_size", 0))
        resolution = int(data_params["resolution"])
        model = EpiFoldLightning.load_from_checkpoint(args.checkpoint, map_location="cpu")
        model.eval().to(device)
        fasta = Fasta(str(args.fasta), as_raw=True, sequence_always_upper=True)
        for locus in DEFAULT_LOCI:
            print(f"Running {locus.name} ({locus.chrom}:{locus.center0 + 1})", flush=True)
            result = run_locus(
                model=model,
                fasta=fasta,
                locus=locus,
                input_length=input_length,
                crop_bins=crop_bins,
                resolution=resolution,
                scan_length=args.scan_length,
                batch_size=args.batch_size,
                device=device,
                precision=args.precision,
            )
            results.append(result)
            np.savez_compressed(
                args.output_dir / f"{locus.name}.npz",
                sequence=result["sequence"],
                scan_start0=result["scan_start0"],
                scan_end0=result["scan_end0"],
                scores=result["scores"],
                task_scores=result["task_scores"],
                ref_prediction=result["ref_prediction"],
                alt_prediction=result["alt_prediction"],
                chosen_pos0=result["chosen_pos0"],
                chosen_ref=result["chosen_ref"],
                chosen_alt=result["chosen_alt"],
                chosen_score=result["chosen_score"],
                map_start0=result["map_start0"],
                map_end0=result["map_end0"],
            )

    with (args.output_dir / "selected_variants.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("example", "chrom", "pos_1based", "ref", "alt", "score", "note"))
        for result in results:
            locus = result["locus"]
            writer.writerow(
                (
                    locus.name,
                    locus.chrom,
                    int(result["chosen_pos0"]) + 1,
                    result["chosen_ref"],
                    result["chosen_alt"],
                    f"{float(result['chosen_score']):.6f}",
                    locus.note,
                )
            )
    plot_results(results, args.output_dir / "epifold_figure4_examples")
    plot_ctcf_only(results[0], args.output_dir / "epifold_figure4_ctcf")
    (args.output_dir / "checkpoint.txt").write_text(f"{args.checkpoint.resolve()}\n")
    print(f"Saved results to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
