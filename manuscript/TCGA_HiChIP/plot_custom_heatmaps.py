"""Plot 4M model predictions for custom genomic regions."""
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

REGIONS = [
    ("BRCA-94AF19F0", "chr17", 39601089, 44632554),
    ("BRCA-C9C8D426", "chr8",  37070769, 38110156),
    ("BRCA-DD69EDE9", "chr17", 39601089, 44632554),
]

WINDOW = 4_000_000

def load_best_ckpt(run_dir):
    ckpts = glob.glob(f"{run_dir}/lightning_logs/checkpoints/epoch*.ckpt")
    return sorted(ckpts, key=lambda x: float(x.split("val_loss=")[-1].split("-")[0]))[0]

def build_and_predict(model, run_dir, sample, mt, chrom, w_start, w_end):
    with open(f"{run_dir}/lightning_logs/hparams.yaml") as f:
        hp = yaml.safe_load(f)
    dp = hp["data_params"]
    interval_chrom = chrom.replace("chr", "")
    test_df = pd.DataFrame([{"chrom": interval_chrom, "start": w_start, "end": w_end}])
    sources = [SequenceFeatureSource(genome=dp["genome"])]
    if mt == "CNV" and dp.get("cnv_file"):
        sources.append(CNVFeatureSource(f"{EPIFOLD}/{dp['cnv_file']}"))
    target_src = CoolFeatureSource(
        [f"{EPIFOLD}/{f}" for f in dp["cool_files"]],
        resolution=dp["resolution"],
        normalization=dp["target_normalization"],
        crop_size=dp["target_crop_size"],
    )
    ds = ChromatinInteractionDataset(intervals=test_df, input_sources=sources, target_source=target_src)
    model.eval()
    with torch.no_grad():
        x = ds[0][0].unsqueeze(0).cuda()
        model.model = model.model.cuda()
        pred = model.model(x).cpu().numpy()[0].mean(axis=0)
        model.model = model.model.cpu()
        torch.cuda.empty_cache()
    tgt = ds[0][1].numpy().mean(axis=0)
    return tgt, pred, ds


for sample, chrom, r_start, r_end in REGIONS:
    center = (r_start + r_end) // 2
    w_start = max(0, center - WINDOW // 2)
    w_end = w_start + WINDOW
    region_label = f"{chrom}:{w_start}-{w_end}"
    clean_samp = sample.replace("BRCA-", "")

    print(f"\n{sample}  {region_label}")

    # Load seg
    cnv_dir = f"{RESULTS}/{sample}_CNV"
    with open(f"{cnv_dir}/lightning_logs/hparams.yaml") as f:
        hp_cnv = yaml.safe_load(f)
    cnv_path = hp_cnv["data_params"].get("cnv_file")
    seg_df = load_cnv_segments(f"{EPIFOLD}/{cnv_path}") if cnv_path else None
    cnv_track_raw = get_cnv_track(seg_df, chrom, w_start, w_end) if seg_df is not None else None
    cnv_std = float(np.abs(cnv_track_raw - 2).std()) if cnv_track_raw is not None else 0

    # Load models
    ckpt_cnv = load_best_ckpt(f"{RESULTS}/{sample}_CNV")
    ckpt_nocnv = load_best_ckpt(f"{RESULTS}/{sample}_noCNV")
    model_cnv = epifold.lighting.EpiFoldLightning.load_from_checkpoint(ckpt_cnv)
    model_nocnv = epifold.lighting.EpiFoldLightning.load_from_checkpoint(ckpt_nocnv)
    print(f"  CNV: {os.path.basename(ckpt_cnv)}")
    print(f"  noCNV: {os.path.basename(ckpt_nocnv)}")

    # Predict
    tgt_cnv, pred_cnv, _ = build_and_predict(model_cnv, f"{RESULTS}/{sample}_CNV", sample, "CNV", chrom, w_start, w_end)
    tgt_nocnv, pred_nocnv, _ = build_and_predict(model_nocnv, f"{RESULTS}/{sample}_noCNV", sample, "noCNV", chrom, w_start, w_end)

    # Align shapes (model may output slightly smaller matrix due to receptive field)
    tgt_c = tgt_cnv; pred_c = pred_cnv
    if tgt_c.shape != pred_c.shape:
        n = min(tgt_c.shape[0], pred_c.shape[0])
        tgt_c = tgt_c[:n, :n]; pred_c = pred_c[:n, :n]
    scc_cnv = epifold.metrics.calculate_scc(np.exp2(tgt_c), np.exp2(pred_c))

    tgt_n = tgt_nocnv; pred_n = pred_nocnv
    if tgt_n.shape != pred_n.shape:
        n = min(tgt_n.shape[0], pred_n.shape[0])
        tgt_n = tgt_n[:n, :n]; pred_n = pred_n[:n, :n]
    scc_nocnv = epifold.metrics.calculate_scc(np.exp2(tgt_n), np.exp2(pred_n))
    print(f"  CNV SCC={scc_cnv:.4f}  noCNV SCC={scc_nocnv:.4f}")

    # Plot
    fig, axes = plt.subplots(1, 4, figsize=(24, 5), dpi=100)
    fig.suptitle(f"{clean_samp}  {region_label}  CNV_std={cnv_std:.3f}", fontsize=10, y=1.02)

    axes[0].imshow(tgt_c, vmin=0, vmax=2, cmap="Reds", aspect="auto")
    axes[0].set_title("Target", fontsize=9)
    axes[0].set_xticks([]); axes[0].set_yticks([])

    axes[1].imshow(pred_c, vmin=0, vmax=2, cmap="Reds", aspect="auto")
    axes[1].set_title(f"CNV Pred  SCC={scc_cnv:.4f}", fontsize=9)
    axes[1].set_xticks([]); axes[1].set_yticks([])

    axes[2].imshow(pred_n, vmin=0, vmax=2, cmap="Reds", aspect="auto")
    axes[2].set_title(f"noCNV Pred  SCC={scc_nocnv:.4f}", fontsize=9)
    axes[2].set_xticks([]); axes[2].set_yticks([])

    if cnv_track_raw is not None:
        pos = np.linspace(w_start, w_end, len(cnv_track_raw))
        axes[3].fill_between(pos, cnv_track_raw, 2, where=(cnv_track_raw >= 2), color="firebrick", alpha=0.7)
        axes[3].fill_between(pos, cnv_track_raw, 2, where=(cnv_track_raw < 2), color="steelblue", alpha=0.7)
        axes[3].axhline(2, color="black", lw=0.6, ls="--")
        axes[3].set_xlim(w_start, w_end)
    axes[3].set_title("Copy Number", fontsize=9)
    axes[3].set_ylabel("CN", fontsize=8)

    fname = f"{OUT_DIR}/{clean_samp}_{chrom}_{w_start}_{w_end}.png"
    fig.savefig(fname, format="png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  -> {os.path.basename(fname)}")

    del model_cnv, model_nocnv
    gc.collect()
    torch.cuda.empty_cache()

print(f"\nDone. See {OUT_DIR}")
