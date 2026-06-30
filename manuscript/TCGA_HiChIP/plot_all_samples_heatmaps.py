"""Plot ALL 5 BRCA samples for 2 genomic regions — 4M models."""
import os, sys, yaml, glob, torch, gc
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, "/gpfs/projects/p32700/EpiFold/src")
import epifold.lighting, epifold.metrics
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import SequenceFeatureSource, CNVFeatureSource, CoolFeatureSource
from epifold.data.cnv_utils import load_cnv_segments, get_cnv_track

EPIFOLD = "/gpfs/projects/p32700/EpiFold"
RESULTS  = f"{EPIFOLD}/tmp/TCGA_HiChIP"
OUT_DIR  = f"{EPIFOLD}/manuscript/TCGA_HiChIP/results/heatmaps_4M"
os.makedirs(OUT_DIR, exist_ok=True)

SAMPLES = ["BRCA-8D1E6006", "BRCA-94AF19F0", "BRCA-C147AAD5", "BRCA-C9C8D426", "BRCA-DD69EDE9"]
REGIONS = [
    ("chr17:39.8M-43.8M", "chr17", 39816821, 43816821),
    ("chr17:39.6M-43.6M", "chr17", 39600000, 43600000),
    ("chr17:39M-43M", "chr17", 39000000, 43000000),
    ("chr8:35.6M-39.6M",  "chr8",  35590462, 39590462),
]

def load_best_ckpt(run_dir):
    ckpts = glob.glob(f"{run_dir}/lightning_logs/checkpoints/epoch*.ckpt")
    return sorted(ckpts, key=lambda x: float(x.split("val_loss=")[-1].split("-")[0]))[0]

for region_name, chrom, w_start, w_end in REGIONS:
    chrom_bare = chrom.replace("chr", "")
    print(f"\n{'='*70}")
    print(f"Region: {region_name}  ({chrom}:{w_start}-{w_end})")
    print(f"{'='*70}")

    n_samples = len(SAMPLES)
    fig = plt.figure(figsize=(4 * n_samples + 0.5, 14), dpi=100)
    gs = fig.add_gridspec(4, n_samples + 1, height_ratios=[4, 4, 4, 1], hspace=0.3, wspace=0.2,
                          width_ratios=[1] * n_samples + [0.05])
    axes = np.empty((4, n_samples), dtype=object)
    for r in range(4):
        for c in range(n_samples):
            axes[r, c] = fig.add_subplot(gs[r, c])

    row_labels = ["Target", "CNV Pred", "noCNV Pred", "Copy Number"]
    for r, lbl in enumerate(row_labels):
        axes[r, 0].set_ylabel(lbl, fontsize=10, fontweight="bold", rotation=0, ha="right", va="center", labelpad=30)

    # Shared y-limits for CNV tracks
    cnv_tracks_data = []
    cnv_tracks_log = []
    for col, sample in enumerate(SAMPLES):
        cnv_dir = f"{RESULTS}/{sample}_CNV"
        with open(f"{cnv_dir}/lightning_logs/hparams.yaml") as f:
            hp_cnv = yaml.safe_load(f)
        cnv_path = hp_cnv["data_params"].get("cnv_file")
        seg_df = load_cnv_segments(f"{EPIFOLD}/{cnv_path}") if cnv_path else None
        track = get_cnv_track(seg_df, chrom, w_start, w_end) if seg_df is not None else None
        cnv_tracks_data.append(track)
        cnv_tracks_log.append(np.log2(np.maximum(track, 1e-6) / 2.0) if track is not None else None)
    cnv_ymin, cnv_ymax = -2, 6

    fig.suptitle(f"All 5 BRCA samples at {chrom}:{w_start}-{w_end}", fontsize=12, y=1.01)

    # Last imshow ref for colorbar
    last_im = None

    for col, sample in enumerate(SAMPLES):
        clean = sample.replace("BRCA-", "")
        axes[0, col].set_title(clean, fontsize=10, fontweight="bold")

        # CNV seg for this sample
        cnv_dir = f"{RESULTS}/{sample}_CNV"
        with open(f"{cnv_dir}/lightning_logs/hparams.yaml") as f:
            hp_cnv = yaml.safe_load(f)
        cnv_path = hp_cnv["data_params"].get("cnv_file")
        seg_df = load_cnv_segments(f"{EPIFOLD}/{cnv_path}") if cnv_path else None
        cnv_track_raw = get_cnv_track(seg_df, chrom, w_start, w_end) if seg_df is not None else None
        cnv_std = float(np.abs(cnv_track_raw - 2).std()) if cnv_track_raw is not None else 0

        print(f"  {sample}  CNV_std={cnv_std:.3f}")

        tgt_all = None
        for mt_idx, mt in enumerate(["CNV", "noCNV"]):
            run_dir = f"{RESULTS}/{sample}_{mt}"
            try:
                with open(f"{run_dir}/lightning_logs/hparams.yaml") as f:
                    hp = yaml.safe_load(f)
            except FileNotFoundError:
                print(f"    {mt}: MISSING")
                axes[1 + mt_idx, col].text(0.5, 0.5, "N/A", ha="center", va="center",
                                            transform=axes[1 + mt_idx, col].transAxes, fontsize=12, color="gray")
                continue

            dp = hp["data_params"]
            test_df = pd.DataFrame([{"chrom": chrom_bare, "start": w_start, "end": w_end}])
            sources = [SequenceFeatureSource(genome=dp["genome"])]
            if mt == "CNV" and dp.get("cnv_file"):
                sources.append(CNVFeatureSource(f"{EPIFOLD}/{dp['cnv_file']}"))
            target_src = CoolFeatureSource(
                [f"{EPIFOLD}/{f}" for f in dp["cool_files"]],
                resolution=dp["resolution"], normalization=dp["target_normalization"],
                crop_size=dp["target_crop_size"],
            )
            ds = ChromatinInteractionDataset(intervals=test_df, input_sources=sources, target_source=target_src)

            ckpt = load_best_ckpt(run_dir)
            model = epifold.lighting.EpiFoldLightning.load_from_checkpoint(ckpt)

            with torch.no_grad():
                x = ds[0][0].unsqueeze(0).cuda()
                model.model = model.model.cuda()
                pred = model.model(x).cpu().numpy()[0].mean(axis=0)
                model.model = model.model.cpu()
                torch.cuda.empty_cache()
            tgt = ds[0][1].numpy().mean(axis=0)

            # Align shapes
            if tgt.shape != pred.shape:
                n = min(tgt.shape[0], pred.shape[0])
                tgt, pred = tgt[:n, :n], pred[:n, :n]

            scc = epifold.metrics.calculate_scc(np.exp2(tgt), np.exp2(pred))

            # Target in row 0 — same 10K resolution as pred, resampled to 800x800
            if mt == "CNV":
                tgt_all = tgt
                tgt_800 = np.kron(tgt, np.ones((2,2)))  # 400x400 -> 800x800
                axes[0, col].imshow(tgt_800, vmin=0, vmax=3, cmap="Reds", aspect="equal", rasterized=True)
                axes[0, col].set_xticks([]); axes[0, col].set_yticks([])

            # Pred — 10K, resampled to 800x800
            pred_row = 1 if mt == "CNV" else 2
            pred_800 = np.kron(pred, np.ones((2,2)))  # 400x400 -> 800x800
            last_im = axes[pred_row, col].imshow(pred_800, vmin=0, vmax=3, cmap="Reds", aspect="equal", rasterized=True)
            axes[pred_row, col].set_title(f"SCC={scc:.3f}", fontsize=8, pad=1, color="black")
            axes[pred_row, col].set_xticks([]); axes[pred_row, col].set_yticks([])

            print(f"    {mt}: SCC={scc:.4f}  ({os.path.basename(ckpt)})")

            del model, ds
            gc.collect()
            torch.cuda.empty_cache()

        # CNV track in row 3 — per-basepair, downsampled to 800 points
        ax_tr = axes[3, col]
        track_log = cnv_tracks_log[col]
        if track_log is not None:
            step = max(1, len(track_log) // 800)
            pos = np.linspace(w_start, w_end, len(track_log))[::step]
            vals = track_log[::step]
            ax_tr.fill_between(pos, vals, 0, where=(vals >= 0), color="firebrick", alpha=0.7, lw=0)
            ax_tr.fill_between(pos, vals, 0, where=(vals < 0), color="steelblue", alpha=0.7, lw=0)
            ax_tr.axhline(0, color="black", lw=0.6, ls="--")
            ax_tr.set_xlim(w_start, w_end)
        ax_tr.set_ylim(cnv_ymin, cnv_ymax)
        ax_tr.set_ylabel("log2(CN/2)", fontsize=6)
        ax_tr.tick_params(labelsize=6)

    if last_im is not None:
        cbar_ax = fig.add_subplot(gs[:, -1])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("log2(contact+1)", fontsize=8)

    # Save downsampled CNV track values to CSV
    for col, sample in enumerate(SAMPLES):
        vals_full = cnv_tracks_log[col]
        if vals_full is not None:
            step = max(1, len(vals_full) // 800)
            vals = vals_full[::step]
            pos = np.linspace(w_start, w_end, len(vals_full))[::step]
            cnv_csv = f"{OUT_DIR}/cnv_{sample}_{chrom}_{w_start}_{w_end}.csv"
            pd.DataFrame({"position": pos, "log2_CN_ratio": vals}).to_csv(cnv_csv, index=False)
            print(f"  CNV saved: {os.path.basename(cnv_csv)}")

    plt.tight_layout()
    fname = f"{OUT_DIR}/all5_{chrom}_{w_start}_{w_end}.pdf"
    fig.savefig(fname, format="pdf", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {os.path.basename(fname)}")

print(f"\nDone. See {OUT_DIR}")
