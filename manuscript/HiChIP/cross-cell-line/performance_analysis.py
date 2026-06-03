"""
Figure 2 scripts — two independent analyses:
  1. Cross-cell-line prediction vs seq-only baseline (scatter)
  2. Distance-stratified SCC — where does seq+chip improve over seq-only?

All output (figures + data) saved to plots/.
"""
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PLOT_DIR = Path(__file__).resolve().parent / "plots"
PLOT_DIR.mkdir(exist_ok=True)

CROSS_RESULTS_DIR = Path(__file__).resolve().parent / "results"
SELF_EVAL_CSV = ROOT / "manuscript" / "results" / "HiChIP_summary" / "hichip_scc_eval.csv"
PRED_DIR = ROOT / "manuscript" / "results" / "HiChIP_summary" / "predictions"

RESOLUTION = 5000
DIST_BINS = np.array([1,2,3,4,5,6,8,10,13,16,20,25,32,40,50,64,80,100,128,160,200,250,300,350,399])
DIST_KB = DIST_BINS * RESOLUTION / 1000
MARK_COLORS = {"H3K27ac": "#2196F3", "H3K27me3": "#E91E63"}

TISSUE_BROAD = {
    "5637":"Urothelial","A549":"Lung","CH157":"CNS","DLD1":"Colorectal",
    "GM12878":"Blood","HCT116":"Colorectal","HepG2":"Liver","IOMM_Lee":"CNS",
    "K562":"Blood","KATOIII":"Gastric","KG1a":"Blood","LNCaP":"Prostate",
    "MCF7":"Breast","MDA_MB_231":"Breast","NCI_N87":"Gastric","OVCAR3":"Ovarian",
    "PANC1":"Pancreatic","PC3":"Prostate","Raji":"Blood","SK_OV_3":"Ovarian","U87_MG":"CNS",
}

# ════════════════════════════════════════════════════════════════════════════
# 1. CROSS-CELL-LINE vs SEQ-ONLY SCATTER
# ════════════════════════════════════════════════════════════════════════════
eval_df = pd.read_csv(SELF_EVAL_CSV)

cross_data = {}
for mark in ["H3K27ac", "H3K27me3"]:
    seq_only_perf = (eval_df[(eval_df["mark"] == mark) & (eval_df["mode"] == "seq_only")]
                     .groupby("sample")["scc"].mean().to_dict())

    records = []
    for f in CROSS_RESULTS_DIR.glob(f"model_*_data_*_{mark}_seq_chip_scc.csv"):
        base = f.name.replace("model_", "").replace(f"_{mark}_seq_chip_scc.csv", "")
        m, d = base.split("_data_")
        df = pd.read_csv(f)
        records.append({"Model": m, "Data": d, "SCC": df["SCC"].mean()})
    cross_df = pd.DataFrame(records)

    rows = []
    for _, r in cross_df.iterrows():
        if r["Data"] in seq_only_perf:
            rows.append({
                "Model": r["Model"],
                "Data": r["Data"],
                "Cross_SCC": r["SCC"],
                "SeqOnly_SCC": seq_only_perf[r["Data"]],
                "SameTissue": TISSUE_BROAD.get(r["Model"]) == TISSUE_BROAD.get(r["Data"]),
            })
    tbl = pd.DataFrame(rows)
    cross_data[mark] = tbl

    # Summary
    n_above = int((tbl["Cross_SCC"] > tbl["SeqOnly_SCC"]).sum())
    print(f"[Cross-cell-line] {mark}: {n_above}/{len(tbl)} ({100*n_above/len(tbl):.1f}%) > seq-only")

    # Save data
    tbl.to_csv(PLOT_DIR / f"cross_cell_line_vs_seqonly_{mark}.csv", index=False)

# ── Scatter plot ─────────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.titlesize": 10, "axes.labelsize": 9})

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, mark in zip(axes, ["H3K27ac", "H3K27me3"]):
    tbl = cross_data[mark]
    ax.scatter(tbl["SeqOnly_SCC"], tbl["Cross_SCC"], c=MARK_COLORS[mark], alpha=0.5, s=12,
               edgecolors="none")

    ax.plot([tbl["SeqOnly_SCC"].min(), tbl["SeqOnly_SCC"].max()],
            [tbl["SeqOnly_SCC"].min(), tbl["SeqOnly_SCC"].max()], "k--", lw=0.8)

    n_above = int((tbl["Cross_SCC"] > tbl["SeqOnly_SCC"]).sum())
    ax.text(0.95, 0.05, f"{n_above}/{len(tbl)} > seq-only",
            transform=ax.transAxes, ha="right", fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.7))
    ax.set_xlabel("seq-only SCC (target cell line)")
    ax.set_ylabel("Cross-prediction SCC")
    ax.set_title(f"{mark}  ({len(tbl)} model→data pairs)", fontweight="bold")
    ax.grid(alpha=0.3)

fig.suptitle("Cross-cell-line prediction vs seq-only baseline", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(PLOT_DIR / "cross_cell_line_vs_seqonly.pdf", bbox_inches="tight", dpi=200)
plt.close()
print("✓ Saved: cross_cell_line_vs_seqonly.pdf")

# ════════════════════════════════════════════════════════════════════════════
# 2. DISTANCE-STRATIFIED SCC
# ════════════════════════════════════════════════════════════════════════════
def scc_ranks(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) < 3:
        return np.nan
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ram, rbm = ra.mean(), rb.mean()
    num = np.sum((ra - ram) * (rb - rbm))
    den = np.sqrt(np.sum((ra - ram)**2) * np.sum((rb - rbm)**2))
    return num / den if den > 0 else np.nan


def distance_scc_one_run(run_name, n_sample=40):
    path = PRED_DIR / f"{run_name}.npz"
    if not path.exists():
        return None
    data = np.load(path)
    preds, targets = data["preds"], data["targets"]
    n = len(preds)
    rng = np.random.RandomState(42)
    idx = rng.choice(n, min(n_sample, n), replace=False)

    all_scc = []
    for i in idx:
        pm = np.exp2(preds[i].mean(0))
        tm = np.exp2(targets[i].mean(0))
        vals = [np.nan] * len(DIST_BINS)
        for j, d in enumerate(DIST_BINS):
            if d < pm.shape[0]:
                dp = np.diag(pm, k=d)
                if len(dp) >= 3:
                    vals[j] = scc_ranks(dp, np.diag(tm, k=d))
        all_scc.append(vals)
    return np.nanmean(np.array(all_scc), axis=0)


meta = pd.read_csv(ROOT / "manuscript" / "HiChIP" / "HiChIP_data_metadata.csv")
ALL_SAMPLES = {mark: sorted(meta[meta["histone_mark"] == mark]["cell_type"].unique())
               for mark in ["H3K27ac", "H3K27me3"]}
print("Computing distance-stratified SCC (all 21 cell lines per mark)...")

dist_results = {}
for mark in ["H3K27ac", "H3K27me3"]:
    samples = ALL_SAMPLES[mark]
    chip_curves, only_curves = [], []
    for s in samples:
        c = distance_scc_one_run(f"{s}_{mark}_5k_2MB_seq_chip")
        o = distance_scc_one_run(f"{s}_{mark}_5k_2MB_seq_only")
        if c is not None:
            chip_curves.append(c)
        if o is not None:
            only_curves.append(o)

    n_cells = len(chip_curves)
    chip_mean = np.nanmean(chip_curves, 0)
    chip_sem  = np.nanstd(chip_curves, 0) / np.sqrt(n_cells)
    only_mean = np.nanmean(only_curves, 0)
    only_sem  = np.nanstd(only_curves, 0) / np.sqrt(n_cells)
    delta     = chip_mean - only_mean

    dist_results[mark] = {
        "chip_mean": chip_mean, "chip_sem": chip_sem,
        "only_mean": only_mean, "only_sem": only_sem,
        "delta": delta,
        "n_cells": n_cells,
    }

    # Save data
    df_out = pd.DataFrame({
        "distance_bins": DIST_BINS,
        "distance_kb": DIST_KB,
        "seq_chip_SCC": chip_mean,
        "seq_chip_SEM": chip_sem,
        "seq_only_SCC": only_mean,
        "seq_only_SEM": only_sem,
        "delta_SCC": delta,
    })
    df_out.to_csv(PLOT_DIR / f"distance_stratified_scc_{mark}.csv", index=False)

    short = np.nanmean(delta[DIST_BINS <= 5])
    mid   = np.nanmean(delta[(DIST_BINS > 5) & (DIST_BINS <= 200)])
    long_ = np.nanmean(delta[DIST_BINS > 200])
    print(f"  {mark}: short Δ={short:.4f}, mid Δ={mid:.4f}, long Δ={long_:.4f}")

# ── Plot A: SCC by distance curves ───────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, mark in zip(axes, ["H3K27ac", "H3K27me3"]):
    dr = dist_results[mark]; color = MARK_COLORS[mark]

    ax.plot(DIST_KB, dr["chip_mean"], "-", lw=2, color=color, label="seq+chip (EpiFold)")
    ax.fill_between(DIST_KB, dr["chip_mean"]-dr["chip_sem"], dr["chip_mean"]+dr["chip_sem"],
                    color=color, alpha=0.12)
    ax.plot(DIST_KB, dr["only_mean"], "--", lw=1.2, color=color, alpha=0.55, label="seq-only")
    ax.fill_between(DIST_KB, dr["only_mean"]-dr["only_sem"], dr["only_mean"]+dr["only_sem"],
                    color=color, alpha=0.05)

    # Delta on secondary axis
    ax2 = ax.twinx()
    ax2.plot(DIST_KB, dr["delta"], "k:", lw=1.5, label="Δ (chip − only)")
    ax2.set_ylabel("Δ SCC", fontsize=8, color="gray")
    ax2.tick_params(axis="y", labelsize=7, colors="gray")

    ax.set_xscale("log")
    ax.set_xlabel("Genomic distance (kb)")
    ax.set_ylabel("SCC")
    ax.set_title(f"{mark}  (N={dr['n_cells']} cell lines)", fontweight="bold")
    ax.set_ylim(0, 0.9)
    ax.grid(alpha=0.3, which="both")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=7, loc="lower left")

    ticks = [5, 10, 50, 100, 500, 1000, 2000]
    labels = [f"{t}kb" if t < 1000 else f"{t//1000}Mb" for t in ticks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)

fig.suptitle("Distance-stratified SCC", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(PLOT_DIR / "distance_stratified_scc.pdf", bbox_inches="tight", dpi=200)
plt.close()
print("✓ Saved: distance_stratified_scc.pdf")

# ── Plot B: Improvement by distance range (bar chart) ────────────────────
fig, ax = plt.subplots(figsize=(7, 4.5))
ranges = ["Short\n(5–50kb)", "Mid\n(50kb–1Mb)", "Long\n(>1Mb)"]
x = np.arange(3); w = 0.33

improvement_data = []
for i, (mark, color) in enumerate([("H3K27ac", "#2196F3"), ("H3K27me3", "#E91E63")]):
    d = dist_results[mark]["delta"]
    vals = [
        np.nanmean(d[DIST_BINS <= 5]),
        np.nanmean(d[(DIST_BINS > 5) & (DIST_BINS <= 200)]),
        np.nanmean(d[DIST_BINS > 200]),
    ]
    improvement_data.append({"mark": mark, "range": ranges, "delta": vals})
    bars = ax.bar(x + (i-0.5)*w, vals, w, color=color, alpha=0.85, label=mark)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(ranges, fontsize=8)
ax.set_ylabel("Δ SCC (seq+chip − seq-only)")
ax.set_title("Improvement by distance range", fontweight="bold")
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.3)

# Save bar data
bar_df = pd.DataFrame({
    "mark": ["H3K27ac","H3K27ac","H3K27ac","H3K27me3","H3K27me3","H3K27me3"],
    "range": ["short","mid","long","short","mid","long"],
    "delta_SCC": [
        improvement_data[0]["delta"][0], improvement_data[0]["delta"][1], improvement_data[0]["delta"][2],
        improvement_data[1]["delta"][0], improvement_data[1]["delta"][1], improvement_data[1]["delta"][2],
    ],
})
bar_df.to_csv(PLOT_DIR / "improvement_by_distance_range.csv", index=False)

fig.tight_layout()
fig.savefig(PLOT_DIR / "improvement_by_distance_range.pdf", bbox_inches="tight", dpi=200)
plt.close()
print("✓ Saved: improvement_by_distance_range.pdf")

print(f"\nAll figures and data saved to {PLOT_DIR}/")
