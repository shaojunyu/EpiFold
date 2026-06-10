#!/usr/bin/env python
"""Compare EpiFold H1ESC aux models (1M & 8M) with ORCA on test regions (chr9, chr10)."""
import os, sys, glob, argparse, tempfile
import numpy as np, pandas as pd, yaml, torch
from scipy.stats import pearsonr
from joblib import Parallel, delayed
import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
import epifold.metrics
from epifold.lighting import EpiFoldLightning
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import (
    SequenceFeatureSource, OrcaAuxFeatureSource, CoolFeatureSource,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# hg38 chr sizes for boundary check
CHR_SIZES = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559,
    "chr4": 190214555, "chr5": 181538259, "chr6": 170805979,
    "chr7": 159345973, "chr8": 145138636, "chr9": 138394717,
    "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189,
    "chr16": 90338345, "chr17": 83257441, "chr18": 80373285,
    "chr19": 58617616, "chr20": 64444167, "chr21": 46709983,
    "chr22": 50818468,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_regions", type=int, default=300,
                        help="Number of random test regions")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--n_jobs", type=int, default=8)
    parser.add_argument("--skip_prediction", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    cwd = os.getcwd()
    out_dir = os.path.join(cwd, "manuscript/benchmark/orca/results")
    os.makedirs(out_dir, exist_ok=True)

    # ---- Load ORCA test data ----
    results_dir = os.path.join(cwd, "manuscript/benchmark/results")
    orca_pred = np.load(os.path.join(results_dir, "orca_h1esc_pred.npy"))  # (1030, 250, 250)
    orca_target = np.load(os.path.join(results_dir, "orca_h1esc_targets.npy"))
    test_intervals = pd.read_csv(os.path.join(cwd, "manuscript/benchmark/orca/intervals.csv"))
    # Filter to test chromosomes
    test_intervals = test_intervals[test_intervals["chrom"].isin(["chr9", "chr10"])].reset_index(drop=True)
    print(f"Test intervals: {len(test_intervals)}, ORCA pred: {orca_pred.shape}")

    # ---- Model configs ----
    model_configs = {
        "1M": {
            "dir": os.path.join(cwd, "tmp/orca/EpiFold_H1ESC_aux_model"),
            "window_size": 1_000_000,
            "out_bins": 250,
        },
        "8M": {
            "dir": os.path.join(cwd, "tmp/orca/EpiFold_H1ESC_aux_model_8M"),
            "window_size": 8_000_000,
            "out_bins": 2000,
        },
    }

    # ---- Filter intervals where all window sizes fit ----
    max_window = max(cfg["window_size"] for cfg in model_configs.values())
    valid_mask = []
    half = max_window // 2
    for _, row in test_intervals.iterrows():
        center = (row["start"] + row["end"]) // 2
        ns = center - half
        ne = center + half
        ok = ns >= 0
        if row["chrom"] in CHR_SIZES:
            ok = ok and ne <= CHR_SIZES[row["chrom"]]
        valid_mask.append(ok)
    valid_intervals = test_intervals.iloc[np.array(valid_mask)].reset_index(drop=True)
    valid_orca_pred = orca_pred[np.array(valid_mask)]
    valid_orca_target = orca_target[np.array(valid_mask)]
    print(f"Valid intervals (fits {max_window}bp): {len(valid_intervals)} / {len(test_intervals)}")

    # ---- Randomly select regions ----
    n_total = len(valid_intervals)
    n_select = min(args.n_regions, n_total)
    selected_indices = np.sort(np.random.choice(n_total, size=n_select, replace=False))
    sel_intervals = valid_intervals.iloc[selected_indices].reset_index(drop=True)
    orca_pred_sel = valid_orca_pred[selected_indices]
    orca_target_sel = valid_orca_target[selected_indices]
    print(f"Selected {n_select} regions (seed={args.seed})")

    # ---- Run predictions ----
    pred_cache = {}
    for name, cfg in model_configs.items():
        cache_path = os.path.join(out_dir, f"orca_h1esc_{name}_pred.npy")
        if args.skip_prediction and os.path.exists(cache_path):
            print(f"\nLoading cached {name} predictions...")
            pred_cache[name] = np.load(cache_path)
        else:
            print(f"\n{'='*60}")
            print(f"Running EpiFold H1ESC {name} predictions...")

            with open(os.path.join(cfg["dir"], "lightning_logs/hparams.yaml")) as f:
                config = yaml.safe_load(f)
            dp = config["data_params"]

            # Build intervals (expand to window_size)
            intervals_list = []
            half = cfg["window_size"] // 2
            for _, row in sel_intervals.iterrows():
                center = (row["start"] + row["end"]) // 2
                ns = center - half
                ne = center + half
                intervals_list.append({"chrom": row["chrom"], "start": ns, "end": ne})
            intervals_df = pd.DataFrame(intervals_list)

            # Input sources
            input_sources = [SequenceFeatureSource(genome="hg38")]

            orca_aux_bed = dp.get("orca_aux_bed_file")
            orca_aux_features = dp.get("orca_aux_features_file")
            if orca_aux_bed and orca_aux_features:
                bp = lambda f: os.path.join(cwd, f) if not f.startswith("/") else f
                input_sources.append(OrcaAuxFeatureSource(
                    bp(orca_aux_bed), bp(orca_aux_features)
                ))

            # Target source
            cool_files = dp["cool_files"]
            cool_paths = [os.path.join(cwd, f) if not f.startswith("/") else f for f in cool_files]
            orca_expected = dp.get("orca_expected_npy", [])
            if isinstance(orca_expected, str):
                orca_expected = [orca_expected]
            exp_paths = [os.path.join(cwd, f) if not f.startswith("/") else f for f in orca_expected]

            target_source = CoolFeatureSource(
                cool_paths,
                resolution=dp["resolution"],
                normalization=dp.get("target_normalization", "orca"),
                crop_size=dp.get("target_crop_size", 0),
                orca_expected_npy=exp_paths if exp_paths else None,
            )

            ds = ChromatinInteractionDataset(
                intervals=intervals_df, input_sources=input_sources,
                target_source=target_source,
            )

            # Best checkpoint
            ckpt_files = glob.glob(os.path.join(cfg["dir"], "lightning_logs/checkpoints/epoch*.ckpt"))
            if not ckpt_files:
                ckpt_files = glob.glob(os.path.join(cfg["dir"], "lightning_logs/checkpoints/last.ckpt"))
            def ckpt_key(p):
                bn = os.path.basename(p)
                try:
                    parts = bn.split("-")
                    pearson = float([x for x in parts if x.startswith("val_pearson=")][0].split("=")[1].rstrip(".ckpt"))
                    loss = float([x for x in parts if x.startswith("val_loss=")][0].split("=")[1])
                    return (pearson, -loss)
                except:
                    return (0, 0)
            best_ckpt = max(ckpt_files, key=ckpt_key)
            print(f"  Loading: {os.path.basename(best_ckpt)}")

            # Handle hparams mismatch: some models were saved with wrong input_seq_len
            ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
            hp = ckpt["hyper_parameters"]
            actual_rel_pos = ckpt["state_dict"]["model.rel_pos_emb.weight"].shape[0]
            expected_rel_pos = hp["model_params"]["input_seq_len"] // hp["model_params"]["chunk_size"] + 1
            if actual_rel_pos != expected_rel_pos:
                # Fix hparams to match actual model architecture
                fixed_input_seq_len = (actual_rel_pos - 1) * hp["model_params"]["chunk_size"]
                hp["model_params"]["input_seq_len"] = fixed_input_seq_len
                hp["data_params"]["window_size"] = fixed_input_seq_len
                # Save temp fixed checkpoint
                import tempfile
                tmp = tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False)
                torch.save(ckpt, tmp.name)
                best_ckpt = tmp.name
                print(f"  (patched input_seq_len to {fixed_input_seq_len})")

            model = EpiFoldLightning.load_from_checkpoint(best_ckpt, map_location="cpu")
            model.eval()
            bs = 1 if cfg["window_size"] >= 8_000_000 else 4
            preds = model.predict_on_dataset(ds, devices=[args.device], batch_size=bs)
            np.save(cache_path, preds)
            print(f"  Saved: {preds.shape}")
            pred_cache[name] = preds
            # Free GPU memory
            del model
            torch.cuda.empty_cache()

    # ---- Compute metrics ----
    pred_1m = pred_cache["1M"]  # (n, 1, 250, 250)
    pred_8m = pred_cache["8M"]  # (n, 1, 2000, 2000)

    # Center-crop 8M output from 2000x2000 to 250x250
    cs_8m = (2000 - 250) // 2
    ce_8m = cs_8m + 250

    print(f"\n{'='*60}")
    print("Computing metrics...")

    def calc_metrics(i):
        epi_1m = pred_1m[i, 0].copy()
        epi_8m_full = pred_8m[i, 0]
        epi_8m = epi_8m_full[cs_8m:ce_8m, cs_8m:ce_8m].copy()

        orca_mat = orca_pred_sel[i]
        target_mat = orca_target_sel[i]

        row = {}
        for label, epi_mat in [("1M", epi_1m), ("8M", epi_8m)]:
            pr = pearsonr(target_mat.flatten(), epi_mat.flatten())[0]
            pr_orca = pearsonr(target_mat.flatten(), orca_mat.flatten())[0]
            scc = epifold.metrics.calculate_scc(
                np.exp(epi_mat), np.exp(target_mat), normalize=False, h=3,
            )
            scc_orca = epifold.metrics.calculate_scc(
                np.exp(orca_mat), np.exp(target_mat), normalize=False, h=3,
            )
            row[f"epifold_{label}_pearson"] = pr
            row["orca_pearson"] = pr_orca
            row[f"epifold_{label}_scc"] = scc
            row["orca_scc"] = scc_orca
        return row

    results = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(calc_metrics)(i) for i in tqdm.tqdm(range(n_select), desc="Metrics")
    )

    res_df = sel_intervals.copy()
    for k in results[0]:
        res_df[k] = [r[k] for r in results]

    csv_path = os.path.join(out_dir, "H1ESC_1M_vs_8M_vs_ORCA.csv")
    res_df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"H1ESC EpiFold aux vs ORCA (n={n_select} regions)")
    print(f"{'='*70}")
    print(f"  {'Metric':<30} {'EpiFold 1M':>10} {'EpiFold 8M':>10} {'ORCA':>10}")
    print(f"  {'-'*65}")

    for metric, key_1m, key_8m, key_orca in [
        ("PearsonR", "epifold_1M_pearson", "epifold_8M_pearson", "orca_pearson"),
        ("SCC", "epifold_1M_scc", "epifold_8M_scc", "orca_scc"),
    ]:
        m1, m8, mo = res_df[key_1m].mean(), res_df[key_8m].mean(), res_df[key_orca].mean()
        print(f"  {metric:<30} {m1:10.4f} {m8:10.4f} {mo:10.4f}")

    # ---- Example plots ----
    for label, idx in [("best_1M", res_df["epifold_1M_pearson"].idxmax()),
                        ("median", res_df["epifold_1M_pearson"].abs().sort_values().index[len(res_df)//2])]:
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), dpi=150, constrained_layout=True)

        epi_1m = pred_1m[idx, 0]
        epi_8m = pred_8m[idx, 0, cs_8m:ce_8m, cs_8m:ce_8m]
        orca_mat = orca_pred_sel[idx]
        target_mat = orca_target_sel[idx]

        vmin, vmax = -2, 2
        for ax, mat, title in [
            (axes[0], target_mat, "Target"),
            (axes[1], epi_1m, f"EpiFold 1M\nPR={res_df.loc[idx,'epifold_1M_pearson']:.3f} SCC={res_df.loc[idx,'epifold_1M_scc']:.3f}"),
            (axes[2], epi_8m, f"EpiFold 8M\nPR={res_df.loc[idx,'epifold_8M_pearson']:.3f} SCC={res_df.loc[idx,'epifold_8M_scc']:.3f}"),
            (axes[3], orca_mat, f"ORCA\nPR={res_df.loc[idx,'orca_pearson']:.3f} SCC={res_df.loc[idx,'orca_scc']:.3f}"),
        ]:
            ax.imshow(mat, vmin=vmin, vmax=vmax, cmap="RdBu_r")
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

        r = sel_intervals.iloc[idx]
        fig.suptitle(f"H1ESC  {r['chrom']}:{r['start']}-{r['end']}  ({label})",
                     fontsize=12, fontweight="bold")
        fig.colorbar(axes[-1].images[0], ax=axes, shrink=0.85, pad=0.02).set_label("log(obs/exp)", fontsize=9)
        p = os.path.join(out_dir, f"H1ESC_orca_{label}_example.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {p}")

    # ---- Violin plot ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=150, constrained_layout=True)

    for ax, metric_key, ylabel in [
        (axes[0], "pearson", "Pearson R"),
        (axes[1], "scc", "SCC"),
    ]:
        data = [
            res_df[f"epifold_1M_{metric_key}"],
            res_df[f"epifold_8M_{metric_key}"],
            res_df[f"orca_{metric_key}"],
        ]
        colors = ['#2196F3', '#FF9800', '#9E9E9E']
        bp = ax.violinplot(data, positions=[1, 2, 3], showmeans=True, showmedians=True)
        for i, pc in enumerate(bp['bodies']):
            pc.set_facecolor(colors[i]); pc.set_alpha(0.7)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(['EpiFold 1M', 'EpiFold 8M', 'ORCA'])
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle("H1ESC: EpiFold aux vs ORCA (chr9, chr10)", fontsize=13, fontweight="bold")
    vp = os.path.join(out_dir, "H1ESC_orca_violin.png")
    fig.savefig(vp, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {vp}")
    print("Done!")


if __name__ == "__main__":
    main()
