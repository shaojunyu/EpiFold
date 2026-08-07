# EpiFold vs Akita

This workflow compares two types of 1-Mb EpiFold models on the Akita benchmark:

1. **EpiFold sequence** is one sequence-only model that jointly predicts HFF
   and H1ESC contact maps.
2. **EpiFold + epi** is trained separately for each cell line. The HFF model
   uses DNA plus seven HFF tracks and predicts HFF; the H1ESC model uses DNA
   plus seven H1ESC tracks and predicts H1ESC.

Thus, there are three trained instances in total: one sequence model and two
cell-line-specific epi models. Currently only the sequence model has been
trained. Both epi models still need to be trained with the commands below.

All instances use 1,048,576-bp input windows at 2,048-bp resolution, produce
`448 x 448` outputs after cropping 32 bins per edge, and share the Akita
chromosome split: chr10 for validation, chr11/chr12 for testing, and all
remaining chromosomes for training.

All three instances use `--target_normalization akita` for their contact-map
targets. This keeps the sequence, epi, and original Akita predictions on the
same target scale for downstream comparison. For the epi models,
`--bw_transforms log` is a separate preprocessing step applied only to the
bigWig input signals.

The shared architecture is defined in `epifold_config.yaml`: a 9-block sequence
encoder, symmetric mean/absolute-difference pair features, encoder skip
connections, and an 8-block dilated decoder with a 513-bin receptive field.

Run all commands from the repository root. The documented cluster interpreter
is `/gpfs/projects/p32700/conda_envs/epifold/bin/python`.

## Required data

Contact maps:

```text
tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool
tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool
```

Each epi model uses only the seven tracks from its own cell line:

| Cell type | Tracks |
|---|---|
| HFF | H3K27ac, H3K4me1, H3K4me3, CTCF, H3K27me3, H3K36me3, H3K9me3 |
| H1ESC | H3K27ac, CTCF, H3K27me3, H3K36me3, H3K4me1, H3K4me3, H3K9me3 |

Aligned evaluation additionally requires the original Akita predictions,
targets, and regions:

```text
manuscript/benchmark/akita/results/akita_pred/akita_test_pred.npy
manuscript/benchmark/akita/results/akita_pred/akita_test_target.npy
manuscript/benchmark/akita/results/akita_pred/akita_test_regions.csv
```

## Prepare aligned test intervals

```bash
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python \
manuscript/benchmark/akita/prepare_intervals.py
```

This creates `tmp/akita/epifold_intervals/same_input_1m.csv` and preserves the
original `akita_test_index` needed for paired evaluation.

## Train EpiFold sequence

The sequence-only model has four DNA input channels and jointly predicts the
two cell-type targets. Rerun this command only when retraining the sequence
baseline is necessary.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python \
-m epifold.training.train \
  --cool_files tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool,tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
  --target_normalization akita \
  --window_size 1048576 \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --random_samples_per_epoch 3000 \
  --random_nan_threshold 0.2 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 --num_workers 10 \
  --devices 0 --precision 32-true --seed 42 \
  --pearson_loss_weight 1 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/models/epifold_sequence_1m
```

## Train cell-line-specific EpiFold + epi models

Each epi model uses the same architecture as the sequence model, but has four
DNA channels plus seven bigWig channels and a single contact-map target. A
single `--bw_transforms log` value is broadcast to all seven tracks and applies
`log(x + 1)` before model input. Both models below still need to be trained.

### HFF

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python \
-m epifold.training.train \
  --cool_files tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
  --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
  --bw_transforms log \
  --target_normalization akita \
  --window_size 1048576 \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --random_samples_per_epoch 3000 \
  --random_nan_threshold 0.2 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 --num_workers 10 \
  --devices 0 --precision 32-true --seed 42 \
  --pearson_loss_weight 1 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/models/epifold_epi_hff_1m
```

### H1ESC

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
/gpfs/projects/p32700/conda_envs/epifold/bin/python \
-m epifold.training.train \
  --cool_files tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
  --bw_files manuscript/data/H1ESC/H3K27ac_4DNFIRN137C9.bw,manuscript/data/H1ESC/CTCF_ENCFF332TNJ.bigWig,manuscript/data/H1ESC/H3K27me3_ENCFF671NVD.bigWig,manuscript/data/H1ESC/H3K36me3_ENCFF370UNF.bigWig,manuscript/data/H1ESC/H3K4me1_ENCFF396RXV.bigWig,manuscript/data/H1ESC/H3K4me3_ENCFF255CGD.bigWig,manuscript/data/H1ESC/H3K9me3_ENCFF350QBK.bigWig \
  --bw_transforms log \
  --target_normalization akita \
  --window_size 1048576 \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --random_samples_per_epoch 3000 \
  --random_nan_threshold 0.2 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 --num_workers 10 \
  --devices 0 --precision 32-true --seed 42 \
  --pearson_loss_weight 1 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/models/epifold_epi_h1esc_1m
```

## Prediction and evaluation (pending)

Prediction and evaluation commands will be updated after both cell-line-specific
epi models have finished training. At that point, the evaluation code needs to
map channel 0 from the HFF epi model to the HFF Akita target, and channel 0 from
the H1ESC epi model to the H1ESC Akita target. The current evaluation scripts
have not yet been changed for this layout.
