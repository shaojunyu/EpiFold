# EpiFold vs Akita

This workflow compares two types of 1-Mb EpiFold models on the Akita benchmark:

1. **EpiFold sequence** is one sequence-only model that jointly predicts HFF
   and H1ESC contact maps.
2. **EpiFold + epi** is trained separately for each cell line. The HFF model
   uses DNA plus seven HFF tracks and predicts HFF; the H1ESC model uses DNA
   plus seven H1ESC tracks and predicts H1ESC.

Thus, there are three trained instances in total: one sequence model and two
cell-line-specific epi models. The archive includes the matched sequence model.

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

Run all commands from the repository root with the EpiFold environment active.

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
python \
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
python \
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
`log(x + 1)` before model input.

### HFF

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src \
python \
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
python \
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

## Prediction and evaluation

Use the [single-locus example](../../../README.md#predict-a-test-locus) to load the released sequence model. The [Figure 1 evaluator](../figure1/evaluate_akita.py) aligns predicted windows to the Akita test index and scores the HFF and H1ESC channels separately. Checkpoint names and source arrays for all conditions are listed in the [benchmark manifest](../figure1/benchmark_manifest.csv).

## Sequence-only saturation mutagenesis (Akita Figure 4-style)

`figure4_epifold_ism.py` performs 200-bp single-nucleotide saturation
mutagenesis without shortening the model input. Each mutant is evaluated in
the full 1,048,576-bp sequence window. Following the Akita implementation, the
score is

```text
log(1 + || mean_cell_types(P_alt) - mean_cell_types(P_ref) ||_2)
```

where the L2 norm is taken across the complete 448 x 448 predicted contact
map. The two cell-type predictions are HFF and H1ESC. Run on one GPU with:

```bash
MPLCONFIGDIR=/tmp/mpl-epifold-fig4 \
PYTHONPATH=src \
python -u \
  manuscript/benchmark/akita/figure4_epifold_ism.py \
  --scan-length 200 \
  --batch-size 8 \
  --precision bf16 \
  --output-dir manuscript/benchmark/akita/results/figure4_epifold
```

The combined publication figure is written as both PNG and vector PDF:

```text
manuscript/benchmark/akita/results/figure4_epifold/
  epifold_figure4_examples.png
  epifold_figure4_examples.pdf
  epifold_figure4_ctcf.png
  epifold_figure4_ctcf.pdf
  heldout_chr12_CTCF.npz
  akita_Fig4g_eQTL.npz
  selected_variants.csv
  checkpoint.txt
```

After inference, layout-only changes can be rendered from the saved NPZ files
without loading the model or rerunning mutations:

```bash
MPLCONFIGDIR=/tmp/mpl-epifold-fig4 \
PYTHONPATH=src \
python -u \
  manuscript/benchmark/akita/figure4_epifold_ism.py \
  --plot-only \
  --output-dir manuscript/benchmark/akita/results/figure4_epifold
```

Suggested supplementary legend:

> **EpiFold sequence-only predictions identify sequence determinants of 3D
> genome folding.** In silico saturation mutagenesis scores for every possible
> single-nucleotide substitution across 200-bp regions (left), together with
> reference, selected-alternate, and alternate-minus-reference contact-map
> predictions averaged across HFF and H1ESC (right). Top, a strong shared
> HFF/H1ESC CTCF ChIP-seq-supported motif on chromosome 12, which was held out
> from EpiFold training. The red box marks the 19-bp CTCF motif and the orange
> line marks the displayed G>T substitution. Bottom, the hg38 G>T eQTL near
> *CCZ1* highlighted in Akita Figure 4g; chromosome 7 was not held out during
> EpiFold training. Disruption is the log-transformed L2 distance between full
> alternate and reference predictions. All predictions use the complete
> 1,048,576-bp model input; maps show the central 917,504 bp after the trained
> output crop.
