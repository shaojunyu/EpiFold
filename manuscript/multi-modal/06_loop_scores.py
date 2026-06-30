#!/usr/bin/env python
"""
Analysis 6 — Compute prediction loop scores for called loops.

For every loop in the 05_peak_loop_calling CSVs, looks up the matching
prediction interval and computes per-pixel statistics in each condition
(Target / Seq-only / Seq+ChIP):

    enr  = centre(3×3) / mean(four-corner 3×3)   [APA enrichment, linear scale]
    obs  = linear pixel value at loop anchor pair  (exp2(log2) − 1)
    fold = obs / donut-local expected              (same as loop_calling.py)
    score= −log10(Poisson p-value)                (same as loop_calling.py)

No threshold is applied here — all loops with a matching prediction interval
get scores.  Loops outside any prediction interval get NaN.

Outputs → results/06_loop_scores/
    loop_scores_<scale>_<mark>.csv   (loop table + enr/obs/fold/score per cond)
    loop_scores_summary.csv          (n_loops, n_scored, mean metrics per combo)
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import poisson as _poisson
from joblib import Parallel, delayed

PROJ_DIR_TMP = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ_DIR_TMP, "src"))
from epifold.interpret.loop_calling import LoopParams, _prepare

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR   = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOOP_DIR   = os.path.join(SCRIPT_DIR, "results", "05_loop_calling")
PRED_DIR   = os.path.join(SCRIPT_DIR, "results", "predictions_genome")
OUT_DIR    = os.path.join(SCRIPT_DIR, "results", "06_loop_scores")
os.makedirs(OUT_DIR, exist_ok=True)

MARKS = ["H3K27ac", "H3K27me3", "CTCF", "RNAP2", "H3K4me1"]
SCALES = {
    "4M": {"res": 5_000,  "label": "4Mb / 5kb"},
    "8M": {"res": 10_000, "label": "8Mb / 10kb"},
}
# (npy_key, column_suffix)
CONDS = [("targets",       "target"),
         ("pred_seq_only", "seq_only"),
         ("pred_seq_chip", "seq_chip")]

PAD    = 10
N_JOBS = -1

# LoopParams used for computing obs/fold/score on log2 prediction matrices
PRED_PARAMS = LoopParams(
    method="poisson", is_log2=True,
    donut_w=5, donut_p=2,
    min_dist_bins=1, max_dist_bins=9999,
    fold_thresh=0.0, min_count=0.0, fdr=1.0, nms_radius=0,
)


# ── APA score ─────────────────────────────────────────────────────────────────

def apa_score(mat_log2, bi, bj, pad=PAD):
    """centre(3×3) / four-corner(3×3) on exp2 of log2 prediction."""
    sub = np.exp2(mat_log2[bi - pad:bi + pad + 1,
                           bj - pad:bj + pad + 1])
    if sub.shape != (2 * pad + 1, 2 * pad + 1):
        return np.nan
    centre = sub[pad - 1:pad + 2, pad - 1:pad + 2].mean()
    corner = np.concatenate([sub[:3, :3].ravel(), sub[:3, -3:].ravel(),
                             sub[-3:, :3].ravel(), sub[-3:, -3:].ravel()])
    m = corner.mean()
    return float(centre / m) if m > 0 else np.nan


def pixel_stats(obs_arr, lam_arr, fold_arr, bi, bj):
    """Extract obs, fold, score at a single pixel from pre-computed arrays."""
    obs_v  = float(obs_arr[bi, bj])
    fold_v = float(fold_arr[bi, bj])
    lam_v  = float(lam_arr[bi, bj])
    p      = float(np.clip(_poisson.sf(obs_v - 1, lam_v), 1e-300, 1.0))
    score_v = float(-np.log10(p))
    return obs_v, fold_v, score_v


# ── per-combo worker ──────────────────────────────────────────────────────────

def score_one(scale, mark, scfg):
    res = scfg["res"]

    loop_csv = os.path.join(LOOP_DIR, f"peak_loops_{scale}_{mark}.csv")
    if not os.path.exists(loop_csv):
        print(f"  [{scale} {mark}] no loop CSV, skipping")
        return scale, mark, None

    loops = pd.read_csv(loop_csv)
    if loops.empty:
        print(f"  [{scale} {mark}] 0 loops")
        return scale, mark, loops

    pred_d = os.path.join(PRED_DIR, scale, mark)
    if not os.path.exists(os.path.join(pred_d, "targets.npy")):
        print(f"  [{scale} {mark}] no predictions")
        return scale, mark, None

    intervals = pd.read_csv(os.path.join(pred_d, "intervals.csv"))
    mats      = {k: np.load(os.path.join(pred_d, f"{k}.npy"))
                 for k, _ in CONDS}
    n_bins    = mats["targets"].shape[1]

    # build per-chrom interval index: chrom → list of (idx, start, end)
    iv_idx = {}
    for i, row in intervals.iterrows():
        ch = str(row["chrom"])
        iv_idx.setdefault(ch, []).append((int(i), int(row["start"]), int(row["end"])))

    # lazy cache: iv_i → {cond_key: (obs_arr, lam_arr, fold_arr)}
    prep_cache = {}
    def get_prep(k, iv_i):
        if (k, iv_i) not in prep_cache:
            obs_a, _, _, lam_a, fold_a = _prepare(mats[k][iv_i], PRED_PARAMS)
            prep_cache[(k, iv_i)] = (obs_a, lam_a, fold_a)
        return prep_cache[(k, iv_i)]

    enr_cols   = {k: [] for k, _ in CONDS}
    obs_cols   = {k: [] for k, _ in CONDS}
    fold_cols  = {k: [] for k, _ in CONDS}
    score_cols = {k: [] for k, _ in CONDS}

    for _, lp in loops.iterrows():
        ch = str(lp["chrom"])
        s1 = int(lp["start1"])
        s2 = int(lp["start2"])

        # pick interval giving maximum margin from both anchors to edge
        best_iv = None
        best_margin = -1
        for iv_i, st, en in iv_idx.get(ch, []):
            bi = (s1 - st) // res
            bj = (s2 - st) // res
            if bi < PAD or bj >= n_bins - PAD:
                continue
            margin = min(bi - PAD, n_bins - PAD - bj)
            if margin > best_margin:
                best_margin = margin
                best_iv = (iv_i, st, bi, bj)

        if best_iv is not None:
            iv_i, st, bi, bj = best_iv
            for k, _ in CONDS:
                enr_cols[k].append(apa_score(mats[k][iv_i], bi, bj))
                obs_a, lam_a, fold_a = get_prep(k, iv_i)
                o, f, s = pixel_stats(obs_a, lam_a, fold_a, bi, bj)
                obs_cols[k].append(o)
                fold_cols[k].append(f)
                score_cols[k].append(s)
        else:
            for k, _ in CONDS:
                enr_cols[k].append(np.nan)
                obs_cols[k].append(np.nan)
                fold_cols[k].append(np.nan)
                score_cols[k].append(np.nan)

    for k, sfx in CONDS:
        loops[f"enr_{sfx}"]   = enr_cols[k]
        loops[f"obs_{sfx}"]   = obs_cols[k]
        loops[f"fold_{sfx}"]  = fold_cols[k]
        loops[f"score_{sfx}"] = score_cols[k]

    n_scored = int(loops["enr_target"].notna().sum())
    print(f"  [{scale} {mark}] {len(loops)} loops, {n_scored} scored in predictions")
    return scale, mark, loops


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--marks", nargs="+", choices=MARKS,
                        help="Only score these marks (default: all)")
    args = parser.parse_args()
    run_marks = args.marks if args.marks else MARKS

    jobs = [(scale, mark, scfg)
            for scale, scfg in SCALES.items()
            for mark in run_marks]

    print(f"Scoring {len(jobs)} combos (n_jobs={N_JOBS})…")
    results = Parallel(n_jobs=N_JOBS, verbose=5, prefer="processes")(
        delayed(score_one)(scale, mark, scfg)
        for scale, mark, scfg in jobs
    )

    summ_rows = []
    for scale, mark, loops in results:
        if loops is None or loops.empty:
            continue
        csv_out = os.path.join(OUT_DIR, f"loop_scores_{scale}_{mark}.csv")
        loops.to_csv(csv_out, index=False)

        n_total  = len(loops)
        n_scored = int(loops["enr_target"].notna().sum())
        summ_rows.append({
            "scale":             scale,
            "mark":              mark,
            "n_loops":           n_total,
            "n_scored":          n_scored,
            "mean_enr_target":   round(loops["enr_target"].mean(),    3),
            "mean_enr_seq_only": round(loops["enr_seq_only"].mean(),  3),
            "mean_enr_seq_chip": round(loops["enr_seq_chip"].mean(),  3),
            "mean_fold_target":  round(loops["fold_target"].mean(),   3),
            "mean_fold_seq_only":round(loops["fold_seq_only"].mean(), 3),
            "mean_fold_seq_chip":round(loops["fold_seq_chip"].mean(), 3),
            "mean_score_target": round(loops["score_target"].mean(),  3),
            "mean_score_seq_only":round(loops["score_seq_only"].mean(),3),
            "mean_score_seq_chip":round(loops["score_seq_chip"].mean(),3),
        })

    summ = pd.DataFrame(summ_rows)
    summ.to_csv(os.path.join(OUT_DIR, "loop_scores_summary.csv"), index=False)
    print("\n" + summ.to_string(index=False))
    print(f"\nSaved → {OUT_DIR}")


if __name__ == "__main__":
    main()
