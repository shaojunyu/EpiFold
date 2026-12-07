# CD4 EpiFold training for loop-QTL prediction

This stage trains only the reference CD4 contact-map model. Variant scoring and
QTL evaluation are intentionally deferred until the checkpoints have been
checked.

## Design

- Target: `manuscript/data/iQTL/hic/CD4_merged_all.mcool`
- Genome: hg38
- Input: DNA sequence only (4 channels)
- Window: 4 Mb
- Target resolution: 5 kb (800 x 800)
- Target transform: `log2(raw count + 1)`
- Loss: MSE
- Augmentation: reverse complement only
- Optimizer: AdamW, learning rate 3e-4, weight decay 0.01
- Schedule: 5 warm-up epochs followed by cosine decay
- Stopping: at most 200 epochs; patience 15

The downloaded mcool has `SCALE`, `KR`, `VC`, and `VC_SQRT` bin columns but no
default `weight` column. Do not add `--balance`: the current CLI treats it as a
boolean request for the default `weight` column. The initial model therefore
uses the same raw-count log2 target as the established EpiFold multi-scale
workflow.

Do not enable coordinate-shift augmentation for this run. In the current
intra-chromosomal dataset implementation, a shift is applied to the sequence
input while the target is fetched at the original interval, which would
misalign input and target. Reverse complement is aligned correctly.

## Chromosome folds

Every autosome is a test chromosome in exactly one fold. This is required for
later QTL evaluation: each variant must be scored by a model that did not train
on its chromosome.

| Fold | Validation | Test |
| --- | --- | --- |
| 0 | chr2 | chr1, chr11, chr15, chr20, chr21 |
| 1 | chr3 | chr2, chr9, chr14, chr19, chr22 |
| 2 | chr4 | chr3, chr8, chr10, chr17 |
| 3 | chr5 | chr4, chr7, chr12, chr18 |
| 4 | chr1 | chr5, chr6, chr13, chr16 |

The test sets are balanced to approximately 0.56--0.60 Gb each. Validation
chromosomes are excluded from training but are not used as QTL test data for
that fold.

## 1. Preflight checks

Run from the repository root:

```bash
cd /gpfs/projects/p32700/EpiFold

test -s manuscript/data/iQTL/hic/CD4_merged_all.mcool
test -s manuscript/iQTL/epifold_config_4m_5k.yaml

PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train --help
```

The import can be slow on GPFS. The command should eventually print the CLI
help and exit successfully.

## 2. Train fold 0 first

Use fold 0 as the pilot. It verifies memory use, data throughput, decreasing
validation loss, and checkpoint creation before allocating four more GPUs.

```bash
cd /gpfs/projects/p32700/EpiFold
mkdir -p tmp/iQTL/epifold_cd4_4m_5k/fold0

srun -p gengpu -A p32700 -t 2-00:00:00 \
  --gres=gpu:h100:1 -c 16 --mem=120G \
  -J iqtl_cd4_f0 \
  --output=tmp/iQTL/epifold_cd4_4m_5k/fold0/slurm-%j.log \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/iQTL/hic/CD4_merged_all.mcool \
    --target_normalization log2 \
    --window_size 4000000 \
    --resolution 5000 \
    --rc_prob 0.5 \
    --shift_prob 1 \
    --max_seq_shift 0 \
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
    --model_params manuscript/iQTL/epifold_config_4m_5k.yaml \
    --output_dir tmp/iQTL/epifold_cd4_4m_5k/fold0
```

If an H100 runs out of memory, change only these two options initially:

```text
--batch_size 1 --accumulate_grad_batches 2
```

This preserves an effective batch size of two.

## 3. Check the pilot

While it is running:

```bash
squeue -u "$USER" -o '%.18i %.20j %.2t %.10M %.10l %R'
tail -f tmp/iQTL/epifold_cd4_4m_5k/fold0/slurm-*.log
```

After the first validation epoch, check the metric table:

```bash
python_col=/gpfs/projects/p32700/conda_envs/epifold/bin/python
"$python_col" - <<'PY'
import pandas as pd

p = "tmp/iQTL/epifold_cd4_4m_5k/fold0/lightning_logs/metrics.csv"
d = pd.read_csv(p)
cols = [c for c in ("epoch", "train_loss_epoch", "val_loss", "val_pearson") if c in d]
print(d.loc[d.get("val_loss", pd.Series(index=d.index)).notna(), cols].tail(10).to_string(index=False))
PY
```

A usable pilot must satisfy all of the following:

1. `val_loss` is finite and decreases over the early epochs.
2. `val_pearson` is finite and trends upward.
3. GPU memory is stable rather than increasing each epoch.
4. `lightning_logs/checkpoints/last.ckpt` and at least one best checkpoint exist.
5. The log contains no repeated random-window failures or HDF5 read errors.

## 4. Submit all five folds

Run this only after fold 0 passes the pilot checks. If fold 0 is already
complete, change `FOLDS=(0 1 2 3 4)` to `FOLDS=(1 2 3 4)` so it is not
overwritten.

```bash
cd /gpfs/projects/p32700/EpiFold

FOLDS=(0 1 2 3 4)
VAL_CHROMS=(chr2 chr3 chr4 chr5 chr1)
TEST_CHROMS=(
  chr1,chr11,chr15,chr20,chr21
  chr2,chr9,chr14,chr19,chr22
  chr3,chr8,chr10,chr17
  chr4,chr7,chr12,chr18
  chr5,chr6,chr13,chr16
)

for fold in "${FOLDS[@]}"; do
  out="tmp/iQTL/epifold_cd4_4m_5k/fold${fold}"
  mkdir -p "$out"
  sbatch -p gengpu -A p32700 -t 2-00:00:00 \
    --gres=gpu:h100:1 -c 16 --mem=120G \
    -J "iqtl_cd4_f${fold}" \
    --output="$out/slurm-%j.log" \
    --wrap="env PYTHONPATH=src \
      /gpfs/projects/p32700/conda_envs/epifold/bin/python \
      -m epifold.training.train \
      --cool_files manuscript/data/iQTL/hic/CD4_merged_all.mcool \
      --target_normalization log2 \
      --window_size 4000000 --resolution 5000 \
      --val_chroms ${VAL_CHROMS[$fold]} \
      --test_chroms ${TEST_CHROMS[$fold]} \
      --rc_prob 0.5 --shift_prob 0 --max_seq_shift 0 \
      --random_samples_per_epoch 3000 \
      --batch_size 2 \
      --learning_rate 0.0003 --weight_decay 0.01 \
      --warmup_epochs 5 --max_epochs 200 --patience 15 \
      --num_workers 10 --devices 0 --precision bf16-mixed --seed 42 \
      --model_params manuscript/iQTL/epifold_config_4m_5k.yaml \
      --output_dir $out"
done
```

The 28-GB mcool is on shared GPFS. Start with at most two folds concurrently;
five simultaneous jobs may become I/O-bound even if GPUs are available.

## Expected outputs

Each fold directory should contain:

```text
tmp/iQTL/epifold_cd4_4m_5k/foldN/
├── model.txt
├── model_params.yaml
├── train.log
├── tensorboard_logs/version_0/
└── lightning_logs/
    ├── hparams.yaml
    ├── metrics.csv
    └── checkpoints/
        ├── last.ckpt
        └── epoch=...-val_loss=...-val_pearson=....ckpt
```

Keep all five fold directories. Later variant scoring will select the
checkpoint by the SNP chromosome using the fold table above.

## Akita-normalized 2-Mb retraining

Akita normalization requires an ICE-balanced matrix.  In particular,
`normalize_akita()` calls `clr.matrix(balance=True)`, so Cooler looks for a
`bins/weight` column even when the training CLI reports `balance=False`.
`CD4_merged_all.mcool` contains imported `KR`, `VC`, and `VC_SQRT` columns but
does not contain the standard Cooler `weight` column.  Without the following
one-time preprocessing step, training stops with `No column 'bins/weight'
found` before the model is constructed.

Create Cooler ICE weights only for the 5-kb resolution used by this model:

```bash
cd /gpfs/projects/p32700/EpiFold

/gpfs/projects/p32700/conda_envs/epifold/bin/cooler balance \
  --cis-only \
  --ignore-diags 2 \
  --nproc 10 \
  manuscript/data/iQTL/hic/CD4_merged_all.mcool::resolutions/5000
```

This adds `bins/weight` to the 5-kb group; it does not replace the raw contact
counts.  Do not add `--force` on the first run.  Use it only when deliberately
recomputing an existing `weight` column.

Verify both the column and an Akita target fetch before requesting a GPU:

```bash
env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python - <<'PY'
import cooler
import numpy as np

from epifold.data.normalization import normalize_akita

uri = (
    "manuscript/data/iQTL/hic/CD4_merged_all.mcool"
    "::resolutions/5000"
)
clr = cooler.Cooler(uri)
assert "weight" in clr.bins().columns
target = normalize_akita(clr, ("11", 93_640_000, 95_640_000))
print(target.shape, np.isfinite(target).all(), target.min(), target.max())
assert target.shape == (400, 400)
assert np.isfinite(target).all()
PY
```

Then train the 2-Mb fold-0 model:

```bash
cd /gpfs/projects/p32700/EpiFold

env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/iQTL/hic/CD4_merged_all.mcool \
    --target_normalization akita \
    --window_size 2000000 \
    --resolution 5000 \
    --rc_prob 0.5 \
    --shift_prob 0 \
    --max_seq_shift 0 \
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
    --pearson_loss_weight 1 \
    --model_params manuscript/iQTL/epifold_config_4m_5k.yaml \
    --output_dir tmp/iQTL/epifold_cd4_2m_5k/fold0_akita
```

Shift augmentation is disabled intentionally.  The current intra-chromosomal
dataset fetches shifted input sequence from `new_start:new_end` but fetches the
target from the original `start:end`, so a nonzero sequence shift introduces
input/target coordinate mismatch.  Reverse-complement augmentation remains
coordinate-consistent.

The YAML filename contains `4m`, but it does not hard-code the input length;
`input_seq_len` is supplied by `--window_size`, so the same architecture can
produce a 400 x 400 output for this 2-Mb/5-kb run.

Akita targets are clipped natural-log observed/expected values in `[-2, 2]`,
not `log2(raw count + 1)`.  Variant scoring and heatmap comparison must
therefore use Akita-normalized observed data and must not apply the previous
`exp2(prediction) - 1` raw-count inverse transform.

## Joint CD4+CD8 Akita training

Both input files now contain Cooler `weight` columns at 5-kb resolution.  This
run uses two prediction tasks in this fixed order: task 0 is CD4 and task 1 is
CD8.  It uses a 7-block decoder with a 257-bin receptive field.  No target
cropping is applied: target and prediction matrices remain 400 x 400 bins and
cover the complete 2-Mb input window.

Run from the repository root on two 80-GB GPUs.  Lightning interprets
`--batch_size` per device, so batch size 2 on each GPU gives a global batch
size of 4:

```bash
cd /gpfs/projects/p32700/EpiFold

env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/iQTL/hic/CD4_merged_all.mcool,manuscript/data/iQTL/hic/CD8_merged_all.mcool \
    --target_normalization akita \
    --window_size 2000000 \
    --resolution 5000 \
    --rc_prob 0.5 \
    --shift_prob 0 \
    --max_seq_shift 0 \
    --random_samples_per_epoch 3000 \
    --random_nan_threshold 0.01 \
    --batch_size 2 \
    --learning_rate 0.0003 \
    --weight_decay 0.01 \
    --warmup_epochs 5 \
    --max_epochs 200 \
    --patience 20 \
    --num_workers 10 \
    --devices 0,1 \
    --precision 32-true \
    --seed 42 \
    --pearson_loss_weight 1 \
    --model_params manuscript/iQTL/epifold_config_2m_5k_akita_rf257.yaml \
    --output_dir tmp/iQTL/epifold_cd4_cd8_2m_5k/fold0_akita_rf257_2gpu
```

For a single 80-GB GPU instead, use:

```text
--batch_size 4 --devices 0
```

The checkpoint's task order follows the order of `--cool_files`; do not swap
CD4 and CD8 during evaluation.  Fold 0 keeps chr10 for validation and chr11/
chr12 for the final held-out test through the canonical default split.

## Orca-normalized 2-Mb sequence-only control

The joint 2-Mb Akita run overfits: its best validation Pearson is about 0.40,
whereas the matched Orca 4-Mb sequence-only model reaches about 0.69.  A
fixed-window diagnostic shows that the Orca targets are substantially smoother
than the CD4/CD8 Akita targets.  To separate target preprocessing from model
capacity, train a control using the Orca global expected normalization while
keeping the sequence-only architecture.

First calculate genome-wide balanced cis expected curves.  The saved arrays
contain `log(expected)` indexed by separation in 5-kb bins.  The existing
arrays contain 800 distances; the 2-Mb target uses their first 400 entries.

```bash
cd /gpfs/projects/p32700/EpiFold

PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  scripts/compute_cis_expected.py \
  --cool-file manuscript/data/iQTL/hic/CD4_merged_all.mcool \
  --resolution 5000 \
  --weight-name weight \
  --max-distance-bins 800 \
  --smooth-sigma 0.1 \
  --nproc 20 \
  --output manuscript/data/iQTL/hic/CD4_merged_all.expected.res5000.npy

PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  scripts/compute_cis_expected.py \
  --cool-file manuscript/data/iQTL/hic/CD8_merged_all.mcool \
  --resolution 5000 \
  --weight-name weight \
  --max-distance-bins 800 \
  --smooth-sigma 0.1 \
  --nproc 20 \
  --output manuscript/data/iQTL/hic/CD8_merged_all.expected.res5000.npy
```

Then train the no-crop 2-Mb control on two GPUs.  Task 0 is CD4 and task 1 is
CD8.  Shift augmentation remains disabled because the current dataset shifts
only the input sequence, not the target coordinates.

```bash
cd /gpfs/projects/p32700/EpiFold

env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/iQTL/hic/CD4_merged_all.mcool,manuscript/data/iQTL/hic/CD8_merged_all.mcool \
    --target_normalization orca \
    --orca_expected_npy manuscript/data/iQTL/hic/CD4_merged_all.expected.res5000.npy,manuscript/data/iQTL/hic/CD8_merged_all.expected.res5000.npy \
    --window_size 2000000 \
    --resolution 5000 \
    --rc_prob 0.5 \
    --shift_prob 0 \
    --max_seq_shift 0 \
    --random_samples_per_epoch 3000 \
    --random_nan_threshold 0.01 \
    --batch_size 2 \
    --learning_rate 0.0003 \
    --weight_decay 0.01 \
    --warmup_epochs 5 \
    --max_epochs 200 \
    --patience 20 \
    --num_workers 10 \
    --devices 0,1 \
    --precision bf16-mixed \
    --seed 42 \
    --pearson_loss_weight 1 \
    --model_params manuscript/iQTL/epifold_config_2m_5k_orca_rf257.yaml \
    --output_dir tmp/iQTL/epifold_cd4_cd8_2m_5k/fold0_orca_rf257_2gpu_bf16
```

The model YAML does not hard-code the input length.  `--window_size 2000000`
supplies the input length and produces a full 400 x 400 target and prediction;
`target_crop_size` remains zero.
