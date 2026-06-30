#!/usr/bin/env python
"""
Analysis 5 — Peak-anchored chromatin loop calling.

For each (scale, mark):
  1. Slide overlapping windows across each TEST_CHROM.
  2. Call loops with a Poisson caller (donut local background + distance
     normalisation + BH-FDR) on the raw-count cooler matrix.
  3. Keep only loops where BOTH anchors fall on a ChIP-seq peak bin.
  4. Save loop catalogue → used by 06_loop_attribution.py.

Combos run in parallel with joblib.  After saving CSVs, example heatmaps
with loop circles are saved as PDF for visual QC.

Parameters (tuned interactively on chr11):
  4M / 5kb          : fold≥5, count≥5,  score≥5, FDR 0.01, NMS 40 kb
  8M / 10kb         : fold≥5, count≥10, score≥5, FDR 0.01, NMS 40 kb
  H3K4me1 (5kb/10kb): count = 2 / 4

Outputs → results/05_peak_loop_calling/
    peak_loops_<scale>_<mark>.csv
    loop_counts.csv
    example_loops_<scale>.pdf
"""
import os, sys, gzip, warnings
import numpy as np
import pandas as pd
import yaml
import cooler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from joblib import Parallel, delayed

PROJ_DIR_TMP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR_TMP, "src"))
from epifold.interpret.loop_calling import call_loops as _call_loops, LoopParams

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP_BASE   = os.path.join(PROJ_DIR, "tmp", "multi-modal")
DATA_DIR   = os.path.join(os.path.dirname(SCRIPT_DIR), "data", "HCT116")
OUT_DIR    = os.path.join(SCRIPT_DIR, "results", "05_loop_calling")
os.makedirs(OUT_DIR, exist_ok=True)

# ── configuration ─────────────────────────────────────────────────────────────
MARKS = ["H3K27ac", "H3K27me3", "CTCF", "RNAP2", "H3K4me1"]
SCALES = {
    "4M": {"base": "HCT116",        "res": 5_000,  "label": "4Mb / 5kb"},
    "8M": {"base": "HCT116_8M_10K", "res": 10_000, "label": "8Mb / 10kb"},
}
TEST_CHROMS = None   # None = all chromosomes in cooler

PEAK_FILES = {
    "H3K27ac":  "ENCFF083ADY_HCT116_H3K27ac.bed.gz",
    "H3K27me3": "ENCFF806AYM_HCT116_H3K27me3.bed.gz",
    "CTCF":     "4DNFI4KMVSMY_HCT116_CTCF.bed.gz",
    "RNAP2":    "ENCFF848IHI_HCT116_RNAPII.bed.gz",
    "H3K4me1":  "ENCFF963BLP_HCT116_ H3K4me1.bed.gz",
}

# ── loop-calling parameters ────────────────────────────────────────────────────
MIN_DIST_BP = 100_000
MAX_DIST_BP = 4_000_000
NMS_DIST_BP = 40_000
FOLD_THRESH = 5.0
FDR         = 0.01
MIN_SCORE   = 5.0

MIN_COUNT_BY_RES  = {5_000: 5.0, 10_000: 5.0}
MIN_COUNT_BY_MARK = {"H3K4me1": {5_000: 2.0, 10_000: 2.0}}

def get_min_count(mark, res):
    if mark in MIN_COUNT_BY_MARK:
        return MIN_COUNT_BY_MARK[mark].get(res, 2.0)
    return MIN_COUNT_BY_RES.get(res, 5.0)

# ── sliding window ─────────────────────────────────────────────────────────────
WINDOW_MB = 8
STEP_MB   = 4
N_JOBS    = -1   # use all cores

# ── plot settings ──────────────────────────────────────────────────────────────
EXAMPLE_CHROM = "chr11"
DISP_MB       = 3      # window size for example plots (Mb)
N_EXAMPLES    = 2      # windows per mark to show
LOG2_VMAX     = 6.0
CMAP = LinearSegmentedColormap.from_list(
    "epifold_reds", ["#FFFFFF","#FFDFDF","#FF7575","#FF2626","#F70000"])


# ── helpers ───────────────────────────────────────────────────────────────────

def make_params(mark, res):
    return LoopParams(
        method="poisson",
        min_dist_bins=MIN_DIST_BP // res,
        max_dist_bins=MAX_DIST_BP // res,
        fold_thresh=FOLD_THRESH,
        min_count=get_min_count(mark, res),
        fdr=FDR,
        nms_radius=NMS_DIST_BP // res,
        is_log2=False,
    )


def load_peaks(mark, chrom):
    path = os.path.join(DATA_DIR, PEAK_FILES[mark])
    rows = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if cols[0] != chrom:
                continue
            start = int(cols[1]); end = int(cols[2])
            try:    summit = start + int(cols[9])
            except: summit = (start + end) // 2
            rows.append({"summit": summit})
    return pd.DataFrame(rows)


def get_cool(mark, scfg):
    run_dir = os.path.join(TMP_BASE, scfg["base"], mark, "seq_chip")
    hp_path = os.path.join(run_dir, "lightning_logs", "hparams.yaml")
    if not os.path.exists(hp_path):
        return None
    hp = yaml.safe_load(open(hp_path))["data_params"]
    cf = hp["cool_files"][0]
    cf = cf if os.path.isabs(cf) else os.path.join(PROJ_DIR, cf)
    uri = f"{cf}::resolutions/{scfg['res']}" if cf.endswith(".mcool") else cf
    try:
        return cooler.Cooler(uri)
    except Exception:
        return None


def native_chrom(clr, chrom):
    for cand in (chrom, chrom[3:], f"chr{chrom}"):
        if cand in clr.chromnames:
            return cand
    return None

def to_ucsc(chrom):
    """Ensure chrom has 'chr' prefix for BED / peak lookup."""
    return chrom if chrom.startswith("chr") else f"chr{chrom}"


def call_chrom(clr, chrom, mark, res):
    nc = native_chrom(clr, chrom)
    if nc is None:
        return pd.DataFrame()

    peaks = load_peaks(mark, to_ucsc(chrom))  # BED always uses chr-prefix
    if peaks.empty:
        return pd.DataFrame()
    peaks["bin"] = peaks["summit"] // res
    peak_set = set(peaks["bin"].values)

    chrom_bp  = int(clr.chromsizes[nc])
    n_total   = clr.extent(nc)[1] - clr.extent(nc)[0]
    win_bins  = WINDOW_MB * 1_000_000 // res
    step_bins = STEP_MB   * 1_000_000 // res
    p = make_params(mark, res)

    chunks = []
    for ws in range(0, n_total, step_bins):
        we   = min(ws + win_bins, n_total)
        e_bp = min(we * res, chrom_bp)
        if we - ws < p.min_dist_bins + 2 * p.donut_w + 2:
            continue
        M = clr.matrix(balance=False).fetch(f"{nc}:{ws*res}-{e_bp}").astype(np.float32)
        M = np.nan_to_num(M, nan=0.0)
        df = _call_loops(M, p, return_dataframe=True)
        if df.empty:
            continue
        df["bin1"] += ws
        df["bin2"] += ws
        mask = df["bin1"].isin(peak_set) & df["bin2"].isin(peak_set)
        df   = df[mask]
        if not df.empty:
            chunks.append(df)

    if not chunks:
        return pd.DataFrame()

    loops = (pd.concat(chunks, ignore_index=True)
               .sort_values("score", ascending=False)
               .drop_duplicates(subset=["bin1","bin2"], keep="first")
               .reset_index(drop=True))
    loops = loops[loops["score"] >= MIN_SCORE].reset_index(drop=True)

    loops["chrom"]       = to_ucsc(chrom)
    loops["start1"]      = (loops["bin1"] * res).astype(int)
    loops["end1"]        = ((loops["bin1"] + 1) * res).astype(int)
    loops["start2"]      = (loops["bin2"] * res).astype(int)
    loops["end2"]        = ((loops["bin2"] + 1) * res).astype(int)
    loops["distance_bp"] = (loops["distance"] * res).astype(int)
    return loops[["chrom","start1","end1","start2","end2",
                  "bin1","bin2","distance_bp","obs","expected","fold","score"]]


# ── parallel job unit ──────────────────────────────────────────────────────────

def run_one(scale, scfg, mark):
    res = scfg["res"]
    clr = get_cool(mark, scfg)
    if clr is None:
        print(f"  [{scale} {mark}] cooler not found")
        return scale, mark, None

    chroms = TEST_CHROMS if TEST_CHROMS is not None else clr.chromnames
    dfs = [call_chrom(clr, ch, mark, res) for ch in chroms]
    dfs = [d for d in dfs if not d.empty]
    if not dfs:
        print(f"  [{scale} {mark}] 0 loops")
        return scale, mark, pd.DataFrame()

    loops = pd.concat(dfs, ignore_index=True)
    print(f"  [{scale} {mark}] {len(loops)} loops")
    return scale, mark, loops


# ── example plot ───────────────────────────────────────────────────────────────

def plot_examples(loop_store, scale, scfg):
    res   = scfg["res"]
    n_col = N_EXAMPLES
    n_row = len(MARKS)
    fig, axes = plt.subplots(n_row, n_col,
                             figsize=(5.5 * n_col, 5.0 * n_row), dpi=150)

    for r, mark in enumerate(MARKS):
        loops = loop_store.get((scale, mark))
        clr   = get_cool(mark, scfg)

        # find N_EXAMPLES densest windows on EXAMPLE_CHROM
        if loops is not None and not loops.empty:
            lc = loops[loops["chrom"] == EXAMPLE_CHROM].copy()
            lc["w"] = lc["start1"] // (DISP_MB * 1_000_000)
            top_wins = (lc.groupby("w").size()
                          .sort_values(ascending=False)
                          .head(n_col).index.tolist())
        else:
            top_wins = list(range(n_col))
        # pad if fewer windows than columns
        while len(top_wins) < n_col:
            top_wins.append(top_wins[-1] if top_wins else 0)

        for c, dw in enumerate(top_wins[:n_col]):
            ax = axes[r, c] if n_row > 1 else axes[c]
            s  = int(dw) * DISP_MB * 1_000_000
            e  = s + DISP_MB * 1_000_000

            if clr is None:
                ax.text(0.5, 0.5, "no cooler", ha="center", va="center",
                        transform=ax.transAxes, fontsize=9, color="#aaa")
                ax.axis("off")
                continue

            nc = native_chrom(clr, EXAMPLE_CHROM)
            if nc is None:
                ax.axis("off"); continue

            chrom_bp = int(clr.chromsizes[nc])
            e_clamp  = min(e, chrom_bp)
            M = clr.matrix(balance=False).fetch(f"{nc}:{s}-{e_clamp}").astype(np.float32)
            M = np.nan_to_num(M, nan=0.0)
            R = np.log2(M + 1)
            nb = R.shape[0]
            bs = s // res

            ax.imshow(R, cmap=CMAP, origin="upper", vmin=0, vmax=LOG2_VMAX,
                      aspect="auto", interpolation="nearest")

            # loop circles
            if loops is not None and not loops.empty:
                wl = loops[(loops["chrom"] == EXAMPLE_CHROM) &
                           (loops["bin1"] >= bs) &
                           (loops["bin2"] < bs + nb)]
                if not wl.empty:
                    bi = (wl["bin1"] - bs).values
                    bj = (wl["bin2"] - bs).values
                    ax.scatter(bj, bi, s=60, facecolors="none",
                               edgecolors="#1f77ff", linewidths=1.5, zorder=3)
                    ax.scatter(bi, bj, s=60, facecolors="none",
                               edgecolors="#1f77ff", linewidths=1.5, zorder=3)
                n_panel = len(wl) if not loops.empty else 0
            else:
                n_panel = 0

            ts = max(1, nb // 5)
            tv = list(range(0, nb, ts))
            tt = [f"{(s + v*res)/1e6:.1f}M" for v in tv]
            ax.set_xticks(tv); ax.set_xticklabels(tt, fontsize=7)
            ax.set_yticks(tv); ax.set_yticklabels(tt, fontsize=7)

            title = f"{EXAMPLE_CHROM}:{s//1_000_000}–{e_clamp//1_000_000} Mb  ({n_panel} loops)"
            ax.set_title(title, fontsize=8)
            if c == 0:
                ax.set_ylabel(mark, fontsize=11, fontweight="bold")

    fig.suptitle(f"Peak-anchored loops — {scfg['label']} — HCT116", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT_DIR, f"example_loops_{scale}.pdf")
    plt.savefig(out, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--marks", nargs="+", choices=MARKS,
                        help="Only run these marks (default: all)")
    args = parser.parse_args()
    run_marks = args.marks if args.marks else MARKS

    jobs = [(scale, scfg, mark)
            for scale, scfg in SCALES.items()
            for mark in run_marks]

    print(f"Running {len(jobs)} combos with joblib (n_jobs={N_JOBS})…")
    results = Parallel(n_jobs=N_JOBS, verbose=5, prefer="processes")(
        delayed(run_one)(scale, scfg, mark)
        for scale, scfg, mark in jobs
    )

    # save CSVs
    loop_store = {}
    count_rows = []
    for scale, mark, loops in results:
        n = 0 if (loops is None or loops.empty) else len(loops)
        count_rows.append({"scale": scale, "mark": mark, "n_loops": n})
        if loops is not None and not loops.empty:
            csv_path = os.path.join(OUT_DIR, f"peak_loops_{scale}_{mark}.csv")
            loops.to_csv(csv_path, index=False)
            loop_store[(scale, mark)] = loops

    counts = pd.DataFrame(count_rows)
    counts.to_csv(os.path.join(OUT_DIR, "loop_counts.csv"), index=False)
    print("\n" + counts.pivot(index="mark", columns="scale", values="n_loops").to_string())

    # example plots
    print("\nGenerating example plots…")
    for scale, scfg in SCALES.items():
        plot_examples(loop_store, scale, scfg)

    print(f"\nDone → {OUT_DIR}")


if __name__ == "__main__":
    main()
