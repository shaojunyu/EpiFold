#!/usr/bin/env python3
"""Create statistical and visual summaries of EpiFold QTL variant effects."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, pearsonr, spearmanr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--effects", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(args.effects)
    data = data[data["status"] == "ok"].copy()
    data["abs_predicted_delta"] = data["predicted_delta"].abs()

    direction = binomtest(int(data["direction_match"].sum()), len(data), 0.5)
    direction_ci = direction.proportion_ci(confidence_level=0.95, method="exact")
    spearman = spearmanr(data["predicted_delta"], data["slope"])
    pearson = pearsonr(data["predicted_delta"], data["slope"])
    metrics = {
        "n_qtls": int(len(data)),
        "n_unique_variants": int(data["var_id"].nunique()),
        "direction_matches": int(data["direction_match"].sum()),
        "direction_accuracy": float(data["direction_match"].mean()),
        "direction_accuracy_ci95_low": float(direction_ci.low),
        "direction_accuracy_ci95_high": float(direction_ci.high),
        "direction_binomial_p": float(direction.pvalue),
        "spearman_rho": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
        "median_predicted_delta": float(data["predicted_delta"].median()),
        "median_abs_predicted_delta": float(data["abs_predicted_delta"].median()),
        "max_abs_predicted_delta": float(data["abs_predicted_delta"].max()),
    }
    with open(output_dir / "summary_metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)

    top = data.nlargest(15, "abs_predicted_delta")
    columns = [
        "var_id", "ref", "alt", "phe_chr", "phe_from", "phe_to", "slope",
        "FDR", "ref_loop_score", "alt_loop_score", "predicted_delta",
        "abs_predicted_delta", "direction_match",
    ]
    top[columns].to_csv(output_dir / "top_effects.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    colors = data["phe_chr"].map({"chr11": "#2878B5", "chr12": "#E07B39"})
    axes[0].scatter(data["slope"], data["predicted_delta"], c=colors, alpha=0.8)
    axes[0].axhline(0, color="0.6", linewidth=0.8)
    axes[0].axvline(0, color="0.6", linewidth=0.8)
    axes[0].set_xlabel("Published QTL slope")
    axes[0].set_ylabel("EpiFold ALT - REF loop score")
    axes[0].set_title(f"Spearman rho={spearman.statistic:.3f}, p={spearman.pvalue:.3g}")
    for label in ("rs4409785", top.iloc[0]["var_id"]):
        subset = data[data["var_id"] == label]
        if len(subset):
            row = subset.iloc[0]
            axes[0].annotate(label, (row["slope"], row["predicted_delta"]), fontsize=8)

    axes[1].hist(data["predicted_delta"], bins=20, color="#4C956C", edgecolor="white")
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("EpiFold ALT - REF loop score")
    axes[1].set_ylabel("QTL count")
    axes[1].set_title(f"Median |delta|={data['abs_predicted_delta'].median():.2g}")

    by_chrom = data.groupby("phe_chr")["direction_match"].agg(["sum", "count"])
    accuracy = by_chrom["sum"] / by_chrom["count"]
    axes[2].bar(accuracy.index, accuracy.values, color=["#2878B5", "#E07B39"])
    axes[2].axhline(0.5, color="black", linestyle="--", linewidth=0.8)
    axes[2].set_ylim(0, 1)
    axes[2].set_ylabel("Direction accuracy")
    axes[2].set_title(
        f"Overall {int(data['direction_match'].sum())}/{len(data)}; "
        f"binomial p={direction.pvalue:.3g}"
    )
    for i, (chrom, row) in enumerate(by_chrom.iterrows()):
        axes[2].text(i, accuracy.loc[chrom] + 0.03, f"{int(row['sum'])}/{int(row['count'])}", ha="center")

    fig.savefig(output_dir / "effect_summary.png", dpi=180)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
