# EpiFold vs C.Origami

Figure 1 compares two IMR-90 EpiFold models using the same DNA, ATAC-seq,
CTCF ChIP-seq, chromosome split, and contact-map target definition as the
released C.Origami model:

1. **C.Origami-matched model:** `2,097,152`-bp input and `256 x 256` output.
2. **8M context model:** `8,388,608`-bp input and full `1024 x 1024` output.

The 8M model spans four matched windows. For direct
comparison with C.Origami, crop the central `256 x 256` prediction; no
interpolation is needed.

Run all commands from the repository root with
`python` and `PYTHONPATH=src`.

## Exact C.Origami alignment

C.Origami does not directly predict the native 10-kb cooler grid. For each
`2^21`-bp region it:

1. reads 209 raw-count 10-kb bins;
2. stores contacts as float16;
3. resizes the `209 x 209` matrix to `256 x 256` with anti-aliasing;
4. applies natural `log(count + 1)`.

EpiFold reproduces this with `--target_normalization corigami` and
`--corigami_output_size`. Its model chunk is 8,192 bp, so `2^21 / 8192 = 256`
without a target or prediction resize.

The input channels also follow C.Origami:

- DNA sequence;
- ATAC-seq transformed with natural `log1p`;
- untransformed CTCF log2-fold-change signal.

The split uses chr10 for validation and chr15 for testing. All remaining
chromosomes are available for training.

## Model definitions

| Model | Input | Output | Encoder blocks | Encoder RF | Decoder blocks | Decoder RF |
|---|---:|---:|---:|---:|---:|---:|
| Matched | 2,097,152 bp | `256 x 256` | 11 | 15,356 bp | 7 | 257 bins |
| 8M context | 8,388,608 bp | `1024 x 1024` | 11 | 15,356 bp | 9 | 1,025 bins |

Both configurations use the architecture selected in the Akita and Orca
benchmarks: symmetric mean/absolute-difference pair features, relative-distance
embeddings, and encoder skip connections. The encoder sees
`8192 + 2 x 200 = 8592` bp per token, which is covered by its receptive field.

## Required data

```text
tmp/corigami/data/4DNFIJTOIGOI.mcool
tmp/corigami/data/corigami_data/model_weights/corigami_base.ckpt
tmp/corigami/data/corigami_data/data/hg38/dna_sequence/
tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw
tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw
```

The released resources can be downloaded with:

```bash
mkdir -p tmp/corigami/data
wget "https://zenodo.org/records/7226561/files/corigami_data.tar.gz?download=1" \
  -O tmp/corigami/data/corigami_data.tar.gz
tar -xzf tmp/corigami/data/corigami_data.tar.gz -C tmp/corigami/data
```

The IMR-90 cooler is `4DNFIJTOIGOI.mcool`. Existing fixed chr15 benchmark
coordinates and released C.Origami predictions are under `results/`.

## Train the matched 2M model

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
python \
-m epifold.training.train \
  --cool_files tmp/corigami/data/4DNFIJTOIGOI.mcool \
  --target_normalization corigami \
  --corigami_output_size 256 \
  --bw_files tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw,tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw \
  --bw_transforms log,none \
  --window_size 2097152 \
  --resolution 10000 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
  --val_chroms chr10 --test_chroms chr15 \
  --random_samples_per_epoch 3000 \
  --random_nan_threshold 0.01 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 --num_workers 10 \
  --devices 0 --precision 32-true --seed 42 \
  --model_params manuscript/benchmark/corigami/epifold_config_2m.yaml \
  --output_dir tmp/corigami/models/epifold_corigami_2m_imr90
```

## Train the 8M context model

This model learns the complete `1024 x 1024` target; there is no training-time
crop. Its central C.Origami-matched region is `[384:640, 384:640]`.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
python \
-m epifold.training.train \
  --cool_files tmp/corigami/data/4DNFIJTOIGOI.mcool \
  --target_normalization corigami \
  --corigami_output_size 1024 \
  --bw_files tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw,tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw \
  --bw_transforms log,none \
  --window_size 8388608 \
  --resolution 10000 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
  --val_chroms chr10 --test_chroms chr15 \
  --random_samples_per_epoch 3000 \
  --random_nan_threshold 0.01 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 1 --num_workers 8 \
  --devices 0,1 --precision bf16-mixed --seed 42 \
  --model_params manuscript/benchmark/corigami/epifold_config_8m.yaml \
  --output_dir tmp/corigami/models/epifold_corigami_8m_imr90
```

## Evaluation contract

The released test set has 326 chr15 intervals. Figure 1 uses the 310 shared intervals with a valid 8M context. Compare the full matched-model output and the central `[384:640, 384:640]` bins of the 8M output against the same 256 × 256 target. The primary analysis uses the IMR-90 cooler target. The released C.Origami NPZ targets provide a sensitivity analysis.

The [Figure 1 evaluation script](../figure1/evaluate_corigami.py) computes the 30-bin insulation-profile Pearson correlation and SCC after conversion to linear contacts.
