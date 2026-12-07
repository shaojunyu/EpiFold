# Structural-variant predictions

Supplementary Figure 3c uses SJAUL068292 (GSM5028225). The [panel plotting script](plot_sjaul068292_publication.py) reads the reconstructed experimental map, predicted map and derivative-chromosome inputs from an NPZ. The submitted Methods and the archived Table S3 run use hg38 chr14:99,455,778 (+) followed by chr8:129,446,603 (+), with 2 Mb on each side. The archived run overrides the earlier case coordinates in the prediction script. Check the segments in the run metadata before plotting. The plotting script also has earlier display defaults. Changing the displayed endpoints cannot change which genomic intervals were used to generate the NPZ.

## Earlier cis baseline in SJALL068279

This workflow trains a 4-Mb/5-kb EpiFold model on the H3K27ac HiChIP map from
the primary leukemia sample SJALL068279 (GSM5028224). It is the cis background
model for the later ARID1B--BCL11B structural-variant application.

## Scope

The standard intra-chromosomal EpiFold dataset fetches a square matrix from one
reference chromosome. It therefore does not train on chr6--chr14 trans pixels
created by the rearrangement. This first model learns the sample's cis
H3K27ac-anchored contact landscape. Direct translocation prediction will need a
second stage using either:

1. the EpiFold inter-chromosomal mode for chr6--chr14 contacts; or
2. a patient-specific derivative-chromosome FASTA/contact map, matching the
   strategy used in the source study.

Do not interpret this cis baseline alone as a prediction of the rearranged
junction.

## Data

| Role | File |
| --- | --- |
| HiChIP target | `manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool` |
| H3K27ac input | `manuscript/data/SV_translocation/GSM5028224/GSM5028224_SJALL068279_D1.coverage.bw` |
| Called loops | `manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_loops_SJALL068279.bedpe.gz` |
| Original map | `manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279.hic` |

The converted cooler is single-resolution, hg38, and 5 kb. Its chromosome
labels do not include `chr`; EpiFold performs that conversion only at the
cooler boundary. The bigWig uses `chr`-prefixed hg38 labels.

## Conversion provenance

The checked-out converter is hic2cool tag 1.0.1 (commit
`81255012c5e0a4489ff702ce3f43d8c25672961d`) under the ignored `tmp/`
directory, so the EpiFold conda environment is unchanged. The tag retains a
stale internal version string, so the cooler metadata reports
`generated-by=hic2cool-0.8.3`; the recorded commit identifies the converter
unambiguously.

```bash
cd /gpfs/projects/p32700/EpiFold
mkdir -p tmp/tools
git clone --depth 1 --branch 1.0.1 \
  https://github.com/4dn-dcic/hic2cool.git tmp/tools/hic2cool

PYTHONPATH=tmp/tools/hic2cool \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m hic2cool convert \
  manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279.hic \
  manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool \
  -r 5000 -p 4 -w
```

Warnings about missing mitochondrial intersections or normalization vectors are
expected for this source `.hic`; autosomal conversion must still pass the
checks below.

## Preflight

Run from the repository root before requesting a GPU:

```bash
cd /gpfs/projects/p32700/EpiFold

PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python - <<'PY'
import cooler
import pyBigWig

cool_path = (
    "manuscript/data/SV_translocation/GSM5028224/"
    "GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool"
)
bw_path = (
    "manuscript/data/SV_translocation/GSM5028224/"
    "GSM5028224_SJALL068279_D1.coverage.bw"
)

c = cooler.Cooler(cool_path)
assert c.binsize == 5000
assert c.info["genome-assembly"] == "hg38"
m = c.matrix(balance=False).fetch("1:10000000-14000000")
assert m.shape == (800, 800)

b = pyBigWig.open(bw_path)
assert b.chroms()["chr1"] == 248956422
b.close()

print(c.info)
print("4-Mb/5-kb matrix:", m.shape, "sum:", m.sum())
print("preflight OK")
PY
```

## Model design

- Input: hg38 DNA sequence plus sample-matched H3K27ac coverage
- Input span: 4,000,000 bp
- Target: 800 x 800 H3K27ac HiChIP raw-contact matrix
- Resolution: 5,000 bp
- Target transform: `log2(raw count + 1)`
- BigWig transform: `log(signal + 1)`
- Validation chromosome: chr10
- Test chromosomes: chr11 and chr12
- Loss: MSE
- Augmentation: reverse complement only
- Maximum epochs: 200; early-stopping patience: 15

Do not pass `--balance`. hic2cool stores `KR`, `VC`, and `VC_SQRT`
normalization vectors, but the current EpiFold `--balance` flag requests a
default cooler `weight` column. This baseline follows the existing HiChIP
workflow and trains on log-transformed raw contacts.

Coordinate-shift augmentation is disabled because the current intra-chromosomal
dataset shifts the input sequence but fetches the target from the original
coordinates.

## Training command

```bash
cd /gpfs/projects/p32700/EpiFold

out=tmp/SV-translocation/GSM5028224/epifold_4m_5k_seq_h3k27ac
mkdir -p "$out"

srun -p gengpu -A p32700 -t 2-00:00:00 \
  --gres=gpu:h100:1 -c 16 --mem=120G \
  -J sv_gsm5028224 \
  --output="$out/slurm-%j.log" \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool \
    --bw_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_SJALL068279_D1.coverage.bw \
    --bw_transforms log \
    --target_normalization log2 \
    --window_size 4000000 \
    --resolution 5000 \
    --rc_prob 0.5 \
    --shift_prob 1 \
    --max_seq_shift 200 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --learning_rate 0.0003 \
    --weight_decay 0.01 \
    --warmup_epochs 5 \
    --max_epochs 200 \
    --patience 15 \
    --num_workers 10 \
    --devices 0 \
    --precision bf16-mixed \
    --seed 42 \
    --model_params manuscript/SV-translocation/epifold_config_4m_5k.yaml \
    --output_dir tmp/SV-translocation/GSM5028224/epifold_4m_5k_seq_h3k27ac
```

If the job exceeds GPU memory, use:

```text
--batch_size 1 --accumulate_grad_batches 2
```

## Monitoring

```bash
squeue -u "$USER" -o '%.18i %.22j %.2t %.10M %.10l %R'
tail -f tmp/SV-translocation/GSM5028224/epifold_4m_5k_seq_h3k27ac/slurm-*.log
```

Inspect validation epochs:

```bash
/gpfs/projects/p32700/conda_envs/epifold/bin/python - <<'PY'
import pandas as pd

p = (
    "tmp/SV-translocation/GSM5028224/epifold_4m_5k_seq_h3k27ac/"
    "lightning_logs/metrics.csv"
)
d = pd.read_csv(p)
cols = [c for c in ("epoch", "train_loss_epoch", "val_loss", "val_pearson") if c in d]
print(d.loc[d["val_loss"].notna(), cols].tail(20).to_string(index=False))
PY
```

The checkpoint for downstream work is:

```text
tmp/SV-translocation/GSM5028224/epifold_4m_5k_seq_h3k27ac/lightning_logs/checkpoints/last.ckpt
```

## Hotspot loss from scratch (two GPUs)

This is the current de novo training setup. It uses random model initialization,
two GPUs, the ordinary MSE objective, and a patch-hotspot term weighted by 0.2.
Signal-bin weighting and Pearson loss are disabled. With two GPUs and
`--batch_size 2`, the global batch size is 4.

```bash
cd /gpfs/projects/p32700/EpiFold

MPLCONFIGDIR=/tmp/matplotlib-epifold \
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python -u \
  -m epifold.training.train \
    --cool_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool \
    --bw_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_SJALL068279_D1.coverage.bw \
    --bw_transforms log \
    --target_normalization log2 \
    --window_size 4000000 \
    --resolution 5000 \
    --rc_prob 0.5 \
    --shift_prob 1 \
    --max_seq_shift 200 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --learning_rate 0.0003 \
    --weight_decay 0.01 \
    --warmup_epochs 5 \
    --max_epochs 200 \
    --patience 15 \
    --num_workers 10 \
    --devices 0,1 \
    --precision bf16-mixed \
    --seed 42 \
    --model_params manuscript/SV-translocation/epifold_config_4m_5k.yaml \
    --hotspot_loss_weight 0.2 \
    --hotspot_mode patch \
    --hotspot_min_target 3.4594 \
    --hotspot_patch_size 5 \
    --hotspot_min_center_mean 5 \
    --hotspot_cardinal_enrichment 1.3 \
    --pearson_loss_weight 0 \
    --output_dir tmp/SV-translocation/GSM5028224/epifold_4m_5k_hotspot02_scratch
```

No `--init_checkpoint` is supplied, so this command does not inherit weights or
optimizer state from the baseline or the hotspot fine-tuning run.

## Hotspot model with synthetic-junction negatives

The task-local entry point below mixes 80% ordinary cis windows with 20%
synthetic-junction negatives. Each negative concatenates two random 2-Mb
segments from distinct chromosomes and assembles its target from the two cis
blocks plus the corresponding observed inter-chromosomal background block.
The canonical code under `src/` is unchanged.

Chromosomes 6 and 14 are test-only and are checked at startup to ensure that
neither ordinary nor synthetic training samples can use them. Chromosomes 10
and 11 form the held-out validation split, including synthetic validation
junctions; all remaining chromosomes form the training pool.

```bash
cd /gpfs/projects/p32700/EpiFold

MPLCONFIGDIR=/tmp/matplotlib-epifold \
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python -u \
  manuscript/SV-translocation/train_synthetic_junction.py \
    --cool_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool \
    --bw_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_SJALL068279_D1.coverage.bw \
    --bw_transforms log \
    --target_normalization log2 \
    --window_size 4000000 \
    --resolution 5000 \
    --rc_prob 0.5 \
    --shift_prob 1 \
    --max_seq_shift 200 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --learning_rate 0.0003 \
    --weight_decay 0.01 \
    --warmup_epochs 5 \
    --max_epochs 200 \
    --patience 15 \
    --num_workers 10 \
    --devices 0,1 \
    --precision bf16-mixed \
    --seed 42 \
    --model_params manuscript/SV-translocation/epifold_config_4m_5k.yaml \
    --hotspot_loss_weight 0.2 \
    --hotspot_mode patch \
    --hotspot_min_target 3.4594 \
    --hotspot_patch_size 5 \
    --hotspot_min_center_mean 5 \
    --hotspot_cardinal_enrichment 1.3 \
    --pearson_loss_weight 0 \
    --val_chroms chr10,chr11 \
    --test_chroms chr6,chr14 \
    --synthetic_junction_fraction 0.2 \
    --synthetic_junction_val_fraction 0.2 \
    --forbidden_train_chroms chr6,chr14 \
    --output_dir tmp/SV-translocation/GSM5028224/epifold_4m_5k_hotspot02_synthetic_neg
```

The output directory contains `synthetic_junction_manifest.json`, which records
the exact chromosome pools and provides a leakage audit independent of the
training log.

## Hotspot-loss fine-tuning

This ablation initializes from the best baseline checkpoint, starts a fresh
optimizer, and changes only the loss by adding patch-based hotspot supervision.
Signal-bin weighting and Pearson loss remain disabled. The relatively permissive
patch thresholds retain the compact enhancer--BCL11B-like structures present in
the target while excluding isolated high-count pixels.

```bash
cd /gpfs/projects/p32700/EpiFold

PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool \
    --bw_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_SJALL068279_D1.coverage.bw \
    --bw_transforms log \
    --target_normalization log2 \
    --window_size 4000000 \
    --resolution 5000 \
    --rc_prob 0.5 \
    --shift_prob 1 \
    --max_seq_shift 200 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --learning_rate 0.00003 \
    --weight_decay 0.01 \
    --warmup_epochs 2 \
    --max_epochs 30 \
    --patience 8 \
    --num_workers 10 \
    --devices 0 \
    --precision bf16-mixed \
    --seed 42 \
    --model_params manuscript/SV-translocation/epifold_config_4m_5k.yaml \
    --init_checkpoint 'tmp/SV-translocation/GSM5028224/epifold_4m_5k_seq_h3k27ac_shift200/lightning_logs/checkpoints/epoch=39-step=30000-val_loss=0.0669-val_pearson=0.8481.ckpt' \
    --hotspot_loss_weight 0.5 \
    --hotspot_mode patch \
    --hotspot_min_target 3.4594 \
    --hotspot_patch_size 5 \
    --hotspot_min_center_mean 5 \
    --hotspot_cardinal_enrichment 1.3 \
    --pearson_loss_weight 0 \
    --output_dir tmp/SV-translocation/GSM5028224/epifold_4m_5k_hotspot_ft
```

## SV stripe filtering (recommended inference result)

Activity-matched hard-negative fine-tuning was tested with additional
false-positive penalties of 0.05 and 0.20. Both settings suppressed synthetic
junction background, but also collapsed the three real enhancer-hijacking
contacts. Context-jitter ensembling over five different 4-Mb windows was also
tested and produced almost no change. These are therefore not the recommended
outputs.

The most effective current inference procedure is a two-model confidence gate
followed by a task-local stripe filter. It estimates horizontal and vertical running backgrounds within the two
inter-fragment quadrants, subtracts their maximum, and applies a gain to the
remaining compact 2-D peaks. The cis quadrants are not changed. For the
chr14-first, forward-only prediction from the no-leak synthetic-negative model,
run:

```bash
cd /gpfs/projects/p32700/EpiFold

MPLCONFIGDIR=/tmp/matplotlib-epifold \
/gpfs/projects/p32700/conda_envs/epifold/bin/python \
  manuscript/SV-translocation/filter_sv_stripes.py \
    --input_npz tmp/SV-translocation/GSM5028224/sv_prediction_hotspot02_synthetic_neg_epoch16_chr14_first_no_rc/sjall068279_sv_prediction.npz \
    --consensus_npz tmp/SV-translocation/GSM5028224/sv_screen_hardneg_fp020_epoch4_corrected/sjall068279_sv_prediction.npz \
    --consensus_epsilon 0.2 \
    --consensus_power 1.5 \
    --consensus_gain 20 \
    --consensus_clip 8 \
    --output_dir tmp/SV-translocation/GSM5028224/sv_prediction_two_model_consensus_correct_contacts \
    --window_bins 61 \
    --background_scale 1.0 \
    --gain 2.0 \
    --prediction_vmax 4.0 \
    --filtered_label 'Two-model consensus + stripe filter'
```

The true three contacts share the upper BCL11B anchor at output rows 312--313
and connect to three distinct chr6 regions at columns 465, 484, and 531. The
parallel lower band at row 328 is tracked separately as a false-positive band.
The first model provides strong contacts; the epoch-4 FP-penalized model is used
only as a confidence gate because true contacts survive that fine-tuning better
than the lower band. At 5-kb resolution, the subsequent 61-bin filter
corresponds to 305 kb.

With the corrected regions, the three true patch means change from
`1.341/0.776/0.407` to `1.727/1.410/0.547` and their mean increases from 0.841
to 1.228. The lower false-band mean decreases from 1.571 to 0.755, so the
true/false ratio changes from 0.536 to 1.627. Experimental-zero background p99
also decreases from 0.922 to 0.697. Exact values and parameters are saved in
`metrics.json` beside the plots.

This is an inference-time two-model ranking/denoising operation, not a newly
calibrated contact-count model. The parameters and early-stopping checkpoint
were selected while inspecting SJALL068279, so performance on this sample is
not an independent validation. A future training objective should distill the
two-model survival score and row/column-background separation if calibrated
output amplitudes across independent cases are required.
