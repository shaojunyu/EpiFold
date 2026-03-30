# C.Origami Model Training & Evaluation

- **C.Origami code repo**: https://github.com/tanjimin/C.Origami
- **C.Origami paper**: https://www.nature.com/articles/s41587-022-01612-8

## Data & Model Details

| Item | Description |
| ------ | ------------- |
| **Dataset** | Two Hi-C datasets |
| **Cell lines** | IMR-90 and GM12878 (from Rao et al., 2014) |
| **Input modality** | DNA Seq + ATAC-Seq + CTCF ChIP-seq |
| **Input length** | 2MB (2_097_152 bp) |
| **Output** | Predicted Hi-C contact map for the 2MB region (256 x 256) |
| **Resolution** | ~8kb |

## Environment Setup

```bash
mkdir -p tmp/corigami
cd tmp/corigami

mkdir data
cd data
wget "https://zenodo.org/records/7226561/files/corigami_data.tar.gz?download=1" -O "corigami_data.tar.gz"
wget "https://zenodo.org/record/7226561/files/corigami_data_gm12878_add_on.tar.gz?download=1" -O "corigami_data_gm12878_add_on.tar.gz"

tar -xvzf corigami_data.tar.gz
tar -xvzf corigami_data_gm12878_add_on.tar.gz

# download mcool files from 4DN data portal
# IMR-90: https://data.4dnucleome.org/experiment-set-replicates/4DNES1ZEJNRU/
# GM12878: https://data.4dnucleome.org/experiment-set-replicates/4DNES3JX38V5/

wget https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/b4939d95-4121-4f86-9cc8-29a34eb834ef/4DNFIJTOIGOI.mcool
wget https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/d6abea45-b0bb-4154-9854-1d3075b98097/4DNFIXP4QG5B.mcool

```

## Training & Evaluation

Training and validation settings (as per the original paper):

- validation chromosomes: chr10
- test chromosomes: chr15

1. Generate genomic intervals for evaluation

```bash
python3 manuscript/src/preprocess.py --cool_file tmp/corigami/data/4DNFIJTOIGOI.mcool --output_dir tmp/corigami/IMR90_preprocessed --span_size 2_097_152 --resolution 5_000 --step_size 200_000
cp tmp/corigami/IMR90_preprocessed/intervals.csv manuscript/benchmark/corigami/IMR90_intervals.csv
```

2. Make predictions using the pre-trained C.Origami model

```bash
# CUDA_VISIBLE_DEVICES= corigami-predict --celltype imr90 --chr chr1 --start 500000 --model tmp/corigami/data/corigami_data/model_weights/corigami_base.ckpt --seq tmp/corigami/data/corigami_data/data/hg38/dna_sequence --ctcf tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw --atac tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw

grep "chr15" tmp/corigami/IMR90_preprocessed/intervals.csv
grep "^chr15" tmp/corigami/IMR90_preprocessed/intervals.csv | while IFS=',' read -r chr start end _; do
    echo "Predicting for ${chr}:${start}..."
    CUDA_VISIBLE_DEVICES= corigami-predict --celltype imr90 --chr $chr --start $start --model tmp/corigami/data/corigami_data/model_weights/corigami_base.ckpt --seq tmp/corigami/data/corigami_data/data/hg38/dna_sequence --ctcf tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw --atac tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw --out tmp/corigami/IMR90_chr15_predictions
done
```

- `corigami_pred.ipynb` contains code for loading the predicted contact maps and saving them into a single numpy file for easier downstream analysis.

3. Train EpiFold on the same IMR-90 dataset and compare performance against C.Origami predictions on the test set (chr15).
- use window size of 2.1MB, resolution of 5kb, output size 420x420

```bash
PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/corigami/data/4DNFIJTOIGOI.mcool \
    --target_normalization log2 \
    --bw_files tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw,tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw \
    --val_chroms chr10 --test_chroms chr15 \
    --window_size 2_100_000 --resolution 5_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
    --batch_size 2 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/benchmark/corigami/epifold_config.yaml \
    --output_dir tmp/corigami/EpiFold_IMR90 \
    --pearson_loss_weight 1

PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/corigami/data/4DNFIJTOIGOI.mcool \
    --target_normalization log2 \
    --val_chroms chr10 --test_chroms chr15 \
    --window_size 2_100_000 --resolution 5_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
    --batch_size 2 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/benchmark/corigami/epifold_config.yaml \
    --output_dir tmp/corigami/EpiFold_IMR90_Seq_Only \
    --pearson_loss_weight 1
```
