# EpiFold vs Orca

This benchmark trains two types of EpiFold models for each Orca cell line:

1. **Orca-matched 1M model**: 1,000,000-bp sequence input and a `250 x 250`
   contact-map output at 4-kb resolution.
2. **Long-context 4M model**: 4,000,000-bp sequence input and a full
   `1000 x 1000` contact-map output at 4-kb resolution.

HFF and H1ESC are trained separately, matching Orca's cell-line-specific
models. This gives four trained instances in total. Each model uses DNA plus
the corresponding Orca auxiliary tracks: 22 HFF features or 32 H1ESC features.

Run all commands from the repository root with
`/gpfs/projects/p32700/conda_envs/epifold/bin/python` and `PYTHONPATH=src`.

## Model definitions

| Model type | Input | Transformer bins | Pair/decoder bins | Encoder blocks | Decoder RF | Output |
|---|---:|---:|---:|---:|---:|---:|
| Orca-matched | 1 Mb | 250 | 250 | 10 | 257 bins | `250 x 250` |
| Long context | 4 Mb | 1,000 | 1,000 | 10 | 1,025 bins | `1000 x 1000` |

The long-context model is trained against the complete 4-Mb target. For direct
comparison with Orca, its prediction and target are cropped to the central
`[375:625, 375:625]` region during evaluation, yielding the same 1-Mb
`250 x 250` field as Orca. Full-matrix metrics are retained separately.

Both architectures follow the Akita benchmark ablations: symmetric
mean/absolute-difference pair features, relative-distance embeddings, and
encoder skip connections. Their receptive fields are scaled to their output
sizes at the decoder: the 1-Mb model uses `epifold_config_1m.yaml`, while the
4-Mb model uses `epifold_config_4m.yaml`.

The sequence encoder is intentionally identical because both models predict
4-kb bins. Following the receptive-field calculation reported by the training
code, its 10-block convolutional path has a 7,676-bp receptive field, exceeding
the 4,400-bp encoder window (`4000 + 2 x 200`). This preserves the scale used by
the final Akita model, whose 9-block encoder reports a 3,836-bp receptive field
for a 2,248-bp encoder window (`2048 + 2 x 100`). The different genomic input
spans therefore change the number of transformer tokens, not the definition of
a local bin. The decoder receptive fields are scaled separately to cover the
250-bin and 1,000-bin output maps.

## Required data

Contact maps and Orca expected-contact arrays:

```text
tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool
tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool
tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy
tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy
tmp/orca/data/resources/hff/hff.hg38.bed.sorted.gz
tmp/orca/data/resources/hff/hff.hg38.bed.sorted.features
tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.gz
tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.features
```

The chromosome split follows Orca:

- validation: chr8
- test: chr9 and chr10
- training: all remaining chromosomes

All four models use `--target_normalization orca`. This performs Orca-style
global observed/expected normalization using the corresponding expected array.

## Train Orca-matched 1M models

### HFF

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python \
-m epifold.training.train \
  --cool_files tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
  --target_normalization orca \
  --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy \
  --orca_aux_bed_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.gz \
  --orca_aux_features_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.features \
  --window_size 1000000 \
  --resolution 4000 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
  --val_chroms chr8 --test_chroms chr9,chr10 \
  --random_samples_per_epoch 3000 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 --num_workers 10 \
  --devices 0 --precision 32-true --seed 42 \
  --pearson_loss_weight 1 \
  --model_params manuscript/benchmark/orca/epifold_config_1m.yaml \
  --output_dir tmp/orca/models/epifold_orca_1m_hff
```

### H1ESC

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python \
-m epifold.training.train \
  --cool_files tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
  --target_normalization orca \
  --orca_expected_npy tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy \
  --orca_aux_bed_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.gz \
  --orca_aux_features_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.features \
  --window_size 1000000 \
  --resolution 4000 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
  --val_chroms chr8 --test_chroms chr9,chr10 \
  --random_samples_per_epoch 3000 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 --num_workers 10 \
  --devices 0 --precision 32-true --seed 42 \
  --pearson_loss_weight 1 \
  --model_params manuscript/benchmark/orca/epifold_config_1m.yaml \
  --output_dir tmp/orca/models/epifold_orca_1m_h1esc
```

## Train long-context 4M models

These models predict and learn from the complete `1000 x 1000` target. No
training-time crop is applied.

### HFF

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python \
-m epifold.training.train \
  --cool_files tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
  --target_normalization orca \
  --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy \
  --orca_aux_bed_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.gz \
  --orca_aux_features_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.features \
  --window_size 4000000 \
  --resolution 4000 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
  --val_chroms chr8 --test_chroms chr9,chr10 \
  --random_samples_per_epoch 3000 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 2 --num_workers 10 \
  --devices 0 --precision 32-true --seed 42 \
  --pearson_loss_weight 1 \
  --model_params manuscript/benchmark/orca/epifold_config_4m.yaml \
  --output_dir tmp/orca/models/epifold_orca_4m_hff
```

### H1ESC

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python \
-m epifold.training.train \
  --cool_files tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
  --target_normalization orca \
  --orca_expected_npy tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy \
  --orca_aux_bed_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.gz \
  --orca_aux_features_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.features \
  --window_size 4000000 \
  --resolution 4000 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
  --val_chroms chr8 --test_chroms chr9,chr10 \
  --random_samples_per_epoch 3000 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 2 --num_workers 10 \
  --devices 0 --precision 32-true --seed 42 \
  --pearson_loss_weight 1 \
  --model_params manuscript/benchmark/orca/epifold_config_4m.yaml \
  --output_dir tmp/orca/models/epifold_orca_4m_h1esc
```

## Evaluation

Prediction and fixed-interval evaluation commands will be updated after the
four models finish training. Evaluation will use the existing 1-Mb Orca test
intervals on chr9/chr10 and compare all models against the same `250 x 250`
targets with per-region PearsonR and SCC. The 4M models will also be evaluated
on their complete `1000 x 1000` predictions.

The files currently under `results/epifold_pred/` are from older experiments
and should not be mixed with predictions from the new training runs.
