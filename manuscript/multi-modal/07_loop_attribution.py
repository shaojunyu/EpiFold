#!/usr/bin/env python
"""
Analysis 7 — Loop attribution: seq-dependent vs ChIP-dependent vs unexplained.

For each called loop (from 05_loop_calling) with enr_target >= TARGET_ENR_MIN,
classify using:

    seq_recovery  = enr_seq_only / enr_target

    sequence-dependent : seq_recovery  >= CLASS_TH  (>=0.5)
    ChIP-dependent     : seq_recovery  <  CLASS_TH  and  enr_seq_chip >= CHIP_ENR_MIN  (>=1.5)
    unexplained        : neither condition met

Using an absolute threshold for ChIP (enr_seq_chip >= 1.5) rather than the
recovery ratio avoids penalising loops where enr_target is very high but
enr_seq_chip is still clearly enriched.

Outputs → results/07_loop_attribution/
    loop_attribution_<scale>_<mark>.csv    (loop table + attribution column)
    loop_attribution_summary.csv           (counts / fractions per combo)
    loop_attribution_fractions_<scale>.pdf (stacked bar by mark)
    loop_attribution_scatter_<scale>.pdf   (seq_recovery vs chip_recovery scatter)
    enr_dist_<scale>.pdf                   (APA enr violin per mark)
"""
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCORE_DIR  = os.path.join(SCRIPT_DIR, "results", "06_loop_scores")
OUT_DIR    = os.path.join(SCRIPT_DIR, "results", "07_loop_attribution")
os.makedirs(OUT_DIR, exist_ok=True)

MARKS  = ["H3K27ac", "H3K27me3", "CTCF", "RNAP2", "H3K4me1"]
SCALES = ["4M", "8M"]

TARGET_ENR_MIN = 1.5   # loop must be this enriched in target to be classified
SEQ_ENR_MIN    = 1.1   # absolute enr_seq_only threshold for sequence-dependent
CHIP_ENR_MIN   = 1.5   # absolute enr_seq_chip threshold for ChIP-dependent

CLASS_ORDER  = ["sequence-dependent", "ChIP-dependent", "unexplained"]
CLASS_COLORS = {
    "sequence-dependent": "#8da0cb",
    "ChIP-dependent":     "#fc8d62",
    "unexplained":        "#bdbdbd",
}
COLORS_MARK = dict(zip(MARKS, sns.color_palette("Set2", len(MARKS))))


# ── attribution logic ──────────────────────────────────────────────────────────

def classify(enr_seq_only, enr_seq_chip):
    if enr_seq_only >= SEQ_ENR_MIN:
        return "sequence-dependent"
    if enr_seq_chip >= CHIP_ENR_MIN:
        return "ChIP-dependent"
    return "unexplained"


def assign_attribution(df):
    et = df["enr_target"].fillna(0)
    so = df["enr_seq_only"].fillna(0)
    sc = df["enr_seq_chip"].fillna(0)

    df = df.copy()
    valid = et >= TARGET_ENR_MIN
    attr = pd.Series(np.nan, index=df.index, dtype=object)
    attr[valid] = [classify(s, c) for s, c in zip(so[valid], sc[valid])]
    df["attribution"] = attr
    return df


# ── per-combo ──────────────────────────────────────────────────────────────────

def process_one(scale, mark):
    csv = os.path.join(SCORE_DIR, f"loop_scores_{scale}_{mark}.csv")
    if not os.path.exists(csv):
        return None
    df = pd.read_csv(csv)
    if df.empty:
        return df
    return assign_attribution(df)


# ── plots ──────────────────────────────────────────────────────────────────────

def plot_fractions(summ, scale):
    marks_ord = [m for m in MARKS if m in summ["mark"].values]
    piv = (summ[summ["scale"] == scale]
           .pivot_table(index="mark", columns="category", values="fraction", fill_value=0)
           .reindex(index=marks_ord)
           .reindex(columns=[c for c in CLASS_ORDER if c in summ["category"].values],
                    fill_value=0))

    fig, ax = plt.subplots(figsize=(max(5, len(marks_ord) * 1.4), 4), dpi=150)
    bottom = np.zeros(len(marks_ord))
    for cls in piv.columns:
        ax.bar(range(len(marks_ord)), piv[cls].values, bottom=bottom,
               color=CLASS_COLORS[cls], label=cls, width=0.6)
        bottom += piv[cls].values
    ax.set_xticks(range(len(marks_ord)))
    ax.set_xticklabels(marks_ord, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Fraction of loops")
    ax.set_ylim(0, 1)
    ax.set_title(f"Loop attribution — {scale}  "
                 f"(target≥{TARGET_ENR_MIN}, seq≥{SEQ_ENR_MIN}, chip≥{CHIP_ENR_MIN})")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.7)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, f"loop_attribution_fractions_{scale}.pdf")
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}")


def plot_scatter(all_dfs, scale):
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    for mark in MARKS:
        df = all_dfs.get((scale, mark))
        if df is None or df.empty:
            continue
        sub = df[df["attribution"].notna()]
        ax.scatter(sub["enr_seq_only"].clip(0, 6),
                   sub["enr_seq_chip"].clip(0, 8),
                   s=6, alpha=0.3, color=COLORS_MARK[mark], label=mark)
    ax.axvline(SEQ_ENR_MIN, color="k", ls="--", lw=0.8, label=f"enr_seq_only={SEQ_ENR_MIN}")
    ax.axhline(CHIP_ENR_MIN, color="steelblue", ls="--", lw=0.8,
               label=f"enr_seq_chip={CHIP_ENR_MIN}")
    ax.set_xlabel("enr_seq_only  (absolute APA enrichment)")
    ax.set_ylabel("enr_seq_chip  (absolute APA enrichment)")
    ax.set_title(f"Per-loop Seq-only vs Seq+ChIP enrichment — {scale} — HCT116")
    ax.legend(fontsize=8, markerscale=3)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, f"loop_attribution_scatter_{scale}.pdf")
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}")


def plot_enr_dist(all_dfs, scale):
    marks_with_data = [m for m in MARKS
                       if all_dfs.get((scale, m)) is not None
                       and not all_dfs[(scale, m)].empty]
    if not marks_with_data:
        return
    CONDS = [("enr_target",   "Target",   "#E64B35"),
             ("enr_seq_only", "Seq-only", "#00A087"),
             ("enr_seq_chip", "Seq+ChIP", "#4DBBD5")]
    n = len(marks_with_data)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 4), dpi=150)
    if n == 1:
        axes = [axes]
    for ax, mark in zip(axes, marks_with_data):
        df = all_dfs[(scale, mark)]
        data   = [df[col].dropna().clip(0, 10).values for col, _, _ in CONDS]
        colors = [c for _, _, c in CONDS]
        vp = ax.violinplot(data, positions=[0, 1, 2], showmedians=True,
                           showextrema=False, widths=0.7)
        for pc, col in zip(vp["bodies"], colors):
            pc.set_facecolor(col); pc.set_alpha(0.7)
        vp["cmedians"].set_color("black"); vp["cmedians"].set_linewidth(1.5)
        ax.axhline(TARGET_ENR_MIN, color="black", ls="--", lw=1,
                   label=f"target min={TARGET_ENR_MIN}")
        ax.axhline(1.0, color="#aaa", ls=":", lw=0.8)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Target", "Seq-only", "Seq+ChIP"],
                           rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 10)
        ax.set_ylabel("APA enrichment")
        ax.set_title(mark, fontweight="bold")
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"APA enrichment distribution — {scale}", fontsize=12)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, f"enr_dist_{scale}.pdf")
    plt.savefig(out, bbox_inches="tight"); plt.close()
    print(f"  Saved: {out}")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    all_dfs   = {}
    summ_rows = []

    for scale in SCALES:
        for mark in MARKS:
            df = process_one(scale, mark)
            all_dfs[(scale, mark)] = df
            if df is None or df.empty:
                continue

            df.to_csv(os.path.join(OUT_DIR,
                      f"loop_attribution_{scale}_{mark}.csv"), index=False)

            classified = df[df["attribution"].notna()]
            total = len(classified)
            n_below = int(df["attribution"].isna().sum())
            for cat in CLASS_ORDER:
                n = int((classified["attribution"] == cat).sum())
                summ_rows.append({
                    "scale":          scale,
                    "mark":           mark,
                    "category":       cat,
                    "n":              n,
                    "n_classified":   total,
                    "n_below_target": n_below,
                    "fraction":       round(n / total, 4) if total > 0 else 0,
                })

    summ = pd.DataFrame(summ_rows)
    summ.to_csv(os.path.join(OUT_DIR, "loop_attribution_summary.csv"), index=False)

    piv = (summ.pivot_table(index=["scale", "mark"],
                             columns="category", values="fraction")
               .reindex(columns=CLASS_ORDER)
               .round(3))
    print(f"\nAttribution fractions  (TARGET_ENR_MIN={TARGET_ENR_MIN}, SEQ_ENR_MIN={SEQ_ENR_MIN}, CHIP_ENR_MIN={CHIP_ENR_MIN}):")
    print(piv.to_string())

    cov = summ.groupby(["scale", "mark"]).first()[["n_classified", "n_below_target"]]
    cov["n_total"] = cov["n_classified"] + cov["n_below_target"]
    cov["pct_classified"] = (cov["n_classified"] / cov["n_total"] * 100).round(1)
    print("\nLoop coverage (enr_target ≥ 1.5):")
    print(cov[["n_total", "n_classified", "pct_classified"]].to_string())

    for scale in SCALES:
        plot_fractions(summ, scale)
        plot_scatter(all_dfs, scale)
        plot_enr_dist(all_dfs, scale)

    print(f"\nSaved → {OUT_DIR}")


if __name__ == "__main__":
    main()
