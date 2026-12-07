"""Batch predict inter-chromosomal contacts from a CSV interval file."""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import pearsonr

import epifold.lighting
from epifold.data.sources import (
    SequenceFeatureSource,
    BigWigFeatureSource,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--cool_file", type=str, required=True)
    p.add_argument("--bw_file", type=str, default=None)
    p.add_argument("--resolution", type=int, default=100000)
    p.add_argument("--csv", type=str, required=True)
    p.add_argument("--outdir", type=str, required=True)
    p.add_argument(
        "--publication",
        action="store_true",
        help="Use a two-panel publication layout without residuals or correlations.",
    )
    p.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Optional multi-page PDF containing every region.",
    )
    args = p.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint: {args.checkpoint}")
    model = epifold.lighting.EpiFoldInterLightning.load_from_checkpoint(
        args.checkpoint, map_location=device
    )
    model.eval()
    model.freeze()

    sources = [SequenceFeatureSource(genome="hg38")]
    if args.bw_file:
        sources.append(BigWigFeatureSource(file_paths=args.bw_file))

    import cooler
    clr = cooler.Cooler(f"{args.cool_file}::resolutions/{args.resolution}")

    with open(args.csv) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if args.publication:
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.size": 10,
                "axes.titlesize": 12,
                "axes.labelsize": 10,
                "xtick.labelsize": 9,
                "ytick.labelsize": 9,
                "axes.linewidth": 0.8,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
            }
        )

    pdf = PdfPages(args.pdf) if args.pdf else None
    results = []
    for i, row in enumerate(rows):
        c1 = row["chrom1"]
        s1 = int(row["start1"])
        e1 = int(row["end1"])
        c2 = row["chrom2"]
        s2 = int(row["start2"])
        e2 = int(row["end2"])

        try:
            ch1 = [s.fetch(c1, s1, e1) for s in sources]
            inp1 = torch.tensor(np.concatenate(ch1, axis=0), dtype=torch.float32).unsqueeze(0).to(device)
            ch2 = [s.fetch(c2, s2, e2) for s in sources]
            inp2 = torch.tensor(np.concatenate(ch2, axis=0), dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(inp1, inp2).squeeze().cpu().numpy()

            r1 = f"{c1}:{s1}-{e1}"
            r2 = f"{c2}:{s2}-{e2}"
            gt_raw = clr.matrix(balance=False).fetch(r1, r2).astype(np.float32)
            gt_log = np.log2(gt_raw + 1)

            n_bins = gt_raw.shape[0]
            res_mb = args.resolution / 1e6
            r, _ = pearsonr(pred.flatten(), gt_log.flatten())

            pred_raw = 2**pred - 1
            # Ground truth uses the 0--20 display scale used for the
            # inter-chromosomal contacts. Predictions are typically smoother
            # and lower-amplitude, so give them an independent 0--10 scale.
            gt_vmax = 20.0
            pred_vmax = 10.0

            x_ticks = np.arange(0, gt_raw.shape[1], 10)
            x_labels = [f"{s2 / 1e6 + j * res_mb:.0f}" for j in x_ticks]
            y_ticks = np.arange(0, gt_raw.shape[0], 10)
            y_labels = [f"{s1 / 1e6 + j * res_mb:.0f}" for j in y_ticks]

            if args.publication:
                fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.35))

                extent = [s2 / 1e6, e2 / 1e6, e1 / 1e6, s1 / 1e6]
                im = axes[0].imshow(
                    gt_raw,
                    cmap="YlOrRd",
                    origin="upper",
                    vmin=0,
                    vmax=gt_vmax,
                    extent=extent,
                    interpolation="nearest",
                    aspect="equal",
                    rasterized=True,
                )
                axes[0].set_title("Ground truth")
                pred_im = axes[1].imshow(
                    pred_raw,
                    cmap="YlOrRd",
                    origin="upper",
                    vmin=0,
                    vmax=pred_vmax,
                    extent=extent,
                    interpolation="nearest",
                    aspect="equal",
                    rasterized=True,
                )
                axes[1].set_title("Prediction")
                for ax in axes:
                    ax.set_xlabel(f"{c2} position (Mb)")
                    ax.set_ylabel(f"{c1} position (Mb)")
                    ax.tick_params(direction="out", length=3, width=0.8)
                region_title = (
                    f"{c1}:{s1/1e6:g}–{e1/1e6:g} Mb  ×  "
                    f"{c2}:{s2/1e6:g}–{e2/1e6:g} Mb"
                )
                fig.suptitle(region_title, fontsize=12, y=0.99)
                fig.subplots_adjust(left=0.08, right=0.84, bottom=0.13, top=0.87, wspace=0.24)
                gt_cax = fig.add_axes([0.865, 0.18, 0.015, 0.62])
                gt_colorbar = fig.colorbar(im, cax=gt_cax)
                gt_colorbar.set_label("Ground-truth contact count")
                gt_colorbar.set_ticks([0, 5, 10, 15, 20])
                pred_cax = fig.add_axes([0.935, 0.18, 0.015, 0.62])
                pred_colorbar = fig.colorbar(pred_im, cax=pred_cax)
                pred_colorbar.set_label("Predicted contact count")
                pred_colorbar.set_ticks([0, 5, 10])
            else:
                fig, axes = plt.subplots(1, 3, figsize=(18, 6))

                ax = axes[0]
                im = ax.imshow(gt_raw, cmap="YlOrRd", origin="upper", vmin=0, vmax=gt_vmax)
                ax.set_title("Ground Truth (raw counts)")
                ax.set_xticks(x_ticks); ax.set_xticklabels(x_labels)
                ax.set_yticks(y_ticks); ax.set_yticklabels(y_labels)
                ax.set_xlabel(f"{c2} (Mb)"); ax.set_ylabel(f"{c1} (Mb)")
                plt.colorbar(im, ax=ax, label="raw read count")

                ax = axes[1]
                im = ax.imshow(pred_raw, cmap="YlOrRd", origin="upper", vmin=0, vmax=pred_vmax)
                ax.set_title(f"Prediction (pearson={r:.3f})")
                ax.set_xticks(x_ticks); ax.set_xticklabels(x_labels)
                ax.set_yticks(y_ticks); ax.set_yticklabels(y_labels)
                ax.set_xlabel(f"{c2} (Mb)"); ax.set_ylabel(f"{c1} (Mb)")
                plt.colorbar(im, ax=ax, label="predicted count")

                ax = axes[2]
                residual = pred - gt_log
                vmax_res = max(abs(residual).max(), 0.1)
                im = ax.imshow(residual, cmap="RdBu_r", origin="upper", vmin=-vmax_res, vmax=vmax_res)
                ax.set_title("Residual (pred - gt, log2)")
                ax.set_xticks(x_ticks); ax.set_xticklabels(x_labels)
                ax.set_yticks(y_ticks); ax.set_yticklabels(y_labels)
                ax.set_xlabel(f"{c2} (Mb)"); ax.set_ylabel(f"{c1} (Mb)")
                plt.colorbar(im, ax=ax, label="log2 residual")

                plt.tight_layout()
            fname = f"{c1}_{s1}_{e1}__{c2}_{s2}_{e2}.png"
            outpath = os.path.join(args.outdir, fname)
            plt.savefig(
                outpath,
                dpi=300 if args.publication else 100,
                bbox_inches="tight",
                facecolor="white",
            )
            if pdf is not None:
                pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)

            results.append((c1, s1, e1, c2, s2, e2, r))
            print(f"[{i+1}/{len(rows)}] {c1}:{s1}-{e1} x {c2}:{s2}-{e2}  r={r:.4f}  -> {fname}")
        except Exception as e:
            print(f"[{i+1}/{len(rows)}] {c1}:{s1}-{e1} x {c2}:{s2}-{e2}  FAILED: {e}")
            results.append((c1, s1, e1, c2, s2, e2, None))

    if pdf is not None:
        pdf.close()

    summary_path = os.path.join(args.outdir, "summary.csv")
    with open(summary_path, "w") as f:
        f.write("chrom1,start1,end1,chrom2,start2,end2,pearson\n")
        for r in results:
            c1, s1, e1, c2, s2, e2, pear = r
            pear_str = f"{pear:.4f}" if pear is not None else "NA"
            f.write(f"{c1},{s1},{e1},{c2},{s2},{e2},{pear_str}\n")

    valid = [r[-1] for r in results if r[-1] is not None]
    print(f"\nDone! {len(valid)}/{len(rows)} succeeded.")
    if valid:
        print(f"Mean Pearson: {np.mean(valid):.4f}")
        print(f"Median Pearson: {np.median(valid):.4f}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
