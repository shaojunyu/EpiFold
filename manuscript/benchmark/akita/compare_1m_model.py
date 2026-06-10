#!/usr/bin/env python
"""Compare EpiFold HFF 1M seq+chip model with Akita."""
import os, sys, glob
import numpy as np, pandas as pd, yaml
from scipy.stats import pearsonr
from joblib import Parallel, delayed
import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../src"))
import epifold.metrics
from epifold.lighting import EpiFoldLightning
from epifold.data.dataset import ChromatinInteractionDataset
from epifold.data.sources import SequenceFeatureSource, BigWigFeatureSource, CoolFeatureSource
from cooltools.lib.numutils import set_diag


def from_upper_triu(vector_repr, matrix_len, num_diags):
    z = np.zeros((matrix_len, matrix_len))
    triu_tup = np.triu_indices(matrix_len, num_diags)
    z[triu_tup] = vector_repr
    for i in range(-num_diags + 1, num_diags):
        set_diag(z, np.nan, i)
    return z + z.T


def main():
    cwd = os.getcwd()  # e.g. /gpfs/projects/p32700/EpiFold
    out_dir = os.path.join(cwd, "manuscript/benchmark/akita/results")
    os.makedirs(out_dir, exist_ok=True)

    # Load Akita test data (also used by 2M comparison)
    akita_pred = np.load(os.path.join(cwd, "manuscript/benchmark/akita/results/akita_test_pred.npy"))
    akita_target = np.load(os.path.join(cwd, "manuscript/benchmark/akita/results/akita_test_target.npy"))
    test_regions = pd.read_csv(os.path.join(cwd, "manuscript/benchmark/akita/results/akita_test_regions.csv"))

    np.random.seed(42)
    n_select = 500
    selected_indices = np.sort(np.random.choice(len(test_regions), n_select, replace=False))
    selected_regions = test_regions.iloc[selected_indices].reset_index(drop=True)
    akita_pred_sel = akita_pred[selected_indices]
    akita_target_sel = akita_target[selected_indices]

    # Model config
    model_dir = os.path.join(cwd, "tmp/akita/EpiFold_HFF_train_output_1M_seq_chip")
    with open(f"{model_dir}/lightning_logs/hparams.yaml") as f:
        config = yaml.safe_load(f)
    dp = config["data_params"]

    intervals_df = selected_regions.rename(columns={"chr": "chrom", "stop": "end"})[
        ["chrom", "start", "end"]
    ].copy()

    input_sources = [SequenceFeatureSource(genome="hg38")]
    bw_paths = [os.path.join(cwd, f) if not f.startswith("/") else f for f in dp["bw_files"]]
    input_sources.append(BigWigFeatureSource(bw_paths))

    cool_paths = [os.path.join(cwd, f) if not f.startswith("/") else f for f in dp["cool_files"]]
    target_source = CoolFeatureSource(
        cool_paths, resolution=dp["resolution"],
        normalization=dp["target_normalization"], crop_size=dp["target_crop_size"],
    )

    ds = ChromatinInteractionDataset(
        intervals=intervals_df, input_sources=input_sources, target_source=target_source,
    )

    # Best checkpoint
    ckpt_files = glob.glob(f"{model_dir}/lightning_logs/checkpoints/epoch*.ckpt")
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
    print(f"Loading checkpoint: {os.path.basename(best_ckpt)}")

    model = EpiFoldLightning.load_from_checkpoint(best_ckpt)
    model.eval()
    preds = model.predict_on_dataset(ds, devices=[0], batch_size=8)
    print(f"Predictions: {preds.shape}")

    # Compute per-region metrics
    sample_id = 0  # HFF

    def calc_metrics(i):
        epifold_448 = preds[i, 0].copy()
        akita_pred_mat = from_upper_triu(akita_pred_sel[i][:, sample_id], 448, 2)
        target_mat = from_upper_triu(akita_target_sel[i][:, sample_id], 448, 2)
        for j in range(-1, 2):
            set_diag(epifold_448, np.nan, j)

        epi_flat = np.nan_to_num(epifold_448.flatten())
        ak_flat = np.nan_to_num(akita_pred_mat.flatten())
        tgt_flat = np.nan_to_num(target_mat.flatten())

        row = {
            "epifold_pearson": pearsonr(tgt_flat, epi_flat)[0],
            "akita_pearson": pearsonr(tgt_flat, ak_flat)[0],
            "epifold_scc": epifold.metrics.calculate_scc(
                np.exp(np.nan_to_num(epifold_448)), np.exp(np.nan_to_num(target_mat)),
                normalize=False, h=5,
            ),
            "akita_scc": epifold.metrics.calculate_scc(
                np.exp(np.nan_to_num(akita_pred_mat)), np.exp(np.nan_to_num(target_mat)),
                normalize=False, h=5,
            ),
        }

        for cs in [336, 224, 112]:
            s = (448 - cs) // 2
            e = s + cs
            epi_crop = epifold_448[s:e, s:e].copy()
            ak_crop = akita_pred_mat[s:e, s:e].copy()
            tgt_crop = target_mat[s:e, s:e].copy()
            for j in range(-1, 2):
                set_diag(epi_crop, np.nan, j)
                set_diag(ak_crop, np.nan, j)
                set_diag(tgt_crop, np.nan, j)
            h_val = max(1, 1 if cs <= 100 else (2 if cs <= 250 else 5))
            row[f"epifold_pearson_crop{cs}"] = pearsonr(
                np.nan_to_num(tgt_crop.flatten()), np.nan_to_num(epi_crop.flatten())
            )[0]
            row[f"akita_pearson_crop{cs}"] = pearsonr(
                np.nan_to_num(tgt_crop.flatten()), np.nan_to_num(ak_crop.flatten())
            )[0]
            row[f"epifold_scc_crop{cs}"] = epifold.metrics.calculate_scc(
                np.exp(np.nan_to_num(epi_crop)), np.exp(np.nan_to_num(tgt_crop)),
                normalize=False, h=h_val,
            )
            row[f"akita_scc_crop{cs}"] = epifold.metrics.calculate_scc(
                np.exp(np.nan_to_num(ak_crop)), np.exp(np.nan_to_num(tgt_crop)),
                normalize=False, h=h_val,
            )
        return row

    results = Parallel(n_jobs=8, backend="loky")(
        delayed(calc_metrics)(i) for i in tqdm.tqdm(range(len(preds)), desc="Metrics")
    )

    res_df = selected_regions.copy()
    for k in results[0]:
        res_df[k] = [r[k] for r in results]

    csv_path = os.path.join(out_dir, "HFF_1M_seqchip_vs_akita_comparison.csv")
    res_df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    # Summary
    print("\n" + "=" * 70)
    print("HFF 1M seq+chip vs Akita (n=500 regions)")
    print("=" * 70)
    print(f"  {'Metric':<35} {'EpiFold':>10} {'Akita':>10} {'\u0394':>10} {'\u0394%':>10}")
    print(f"  {'-'*75}")
    pairs = [
        ("PearsonR", "epifold_pearson", "akita_pearson"),
        ("SCC", "epifold_scc", "akita_scc"),
    ]
    for cs in [336, 224, 112]:
        pairs.extend([
            (f"PearsonR_crop{cs}", f"epifold_pearson_crop{cs}", f"akita_pearson_crop{cs}"),
            (f"SCC_crop{cs}", f"epifold_scc_crop{cs}", f"akita_scc_crop{cs}"),
        ])
    for label, ec, ac in pairs:
        em, am = res_df[ec].mean(), res_df[ac].mean()
        d = em - am
        dpct = d / am * 100 if am != 0 else float("inf")
        print(f"  {label:<35} {em:10.4f} {am:10.4f} {d:10.4f} {dpct:9.1f}%")

    # Example plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for label, idx in [
        ("best", res_df["epifold_pearson"].idxmax()),
        ("median", res_df["epifold_pearson"].abs().sort_values().index[len(res_df) // 2]),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=150, constrained_layout=True)
        epi_mat = preds[idx, 0].copy()
        ak_mat = from_upper_triu(akita_pred_sel[idx][:, 0], 448, 2)
        tgt_mat = from_upper_triu(akita_target_sel[idx][:, 0], 448, 2)
        for j in range(-1, 2):
            set_diag(epi_mat, np.nan, j)

        vmin, vmax = -2, 2
        axes[0].imshow(tgt_mat, vmin=vmin, vmax=vmax, cmap="RdBu_r")
        axes[0].set_title("Target", fontsize=11)
        axes[1].imshow(epi_mat, vmin=vmin, vmax=vmax, cmap="RdBu_r")
        axes[1].set_title(
            f"EpiFold HFF 1M+chip\nPearsonR={res_df.loc[idx,'epifold_pearson']:.3f}  "
            f"SCC={res_df.loc[idx,'epifold_scc']:.3f}", fontsize=10,
        )
        axes[2].imshow(ak_mat, vmin=vmin, vmax=vmax, cmap="RdBu_r")
        axes[2].set_title(
            f"Akita\nPearsonR={res_df.loc[idx,'akita_pearson']:.3f}  "
            f"SCC={res_df.loc[idx,'akita_scc']:.3f}", fontsize=10,
        )
        for ax in axes:
            ax.set_xticks([]); ax.set_yticks([])
        r = selected_regions.iloc[idx]
        fig.suptitle(
            f"HFF  {r['chr']}:{r['start']}-{r['stop']}  ({label})",
            fontsize=12, fontweight="bold",
        )
        fig.colorbar(axes[2].images[0], ax=axes, shrink=0.85, pad=0.02).set_label(
            "log(obs/exp)", fontsize=9,
        )
        p = os.path.join(out_dir, f"HFF_1M_seqchip_{label}_example.png")
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved plot: {p}")

    print("Done!")


if __name__ == "__main__":
    main()
