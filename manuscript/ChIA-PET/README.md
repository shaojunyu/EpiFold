# Application of EpiFold model to ChIA-PET data

data: <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE158897>

cell line: HCT116
ChIA-PET target: CTCF
time point: 0h, 6h
data type: ChIA-PET (HiC) & CTCF ChIP-seq, RAD21 ChIP-seq

| Accession  | Data Type        | Time Point | Replicate |
|------------|------------------|------------|-----------|
| GSM5983413 | ChIA-PET (CTCF)  | 0h         | Rep1      |
| GSM5983414 | ChIA-PET (CTCF)  | 0h         | Rep2      |
| GSM5983415 | ChIA-PET (CTCF)  | 6h         | Rep1      |
| GSM5983416 | ChIA-PET (CTCF)  | 6h         | Rep2      |
| GSM5983429 | ChIP-seq (CTCF)  | 0h         | Rep1      |
| GSM5983430 | ChIP-seq (CTCF)  | 6h         | Rep1      |
| GSM5983425 | ChIP-seq (RAD21) | 0h         | Rep1      |
| GSM5983426 | ChIP-seq (RAD21) | 6h         | Rep1      |

## Data processing

1. Download the ChIA-PET data and CTCF ChIP-seq data from the GEO database.

```bash
mkdir -p tmp/chia_pet/data
cd tmp/chia_pet

# Download ChIA-PET data
wget -O data/ChIA_PET_0h_Rep1.hic "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM5983413&format=file&file=GSM5983413%5FChIA%2DPET%5Fhg38%5FHCT116%2DRAD21%2DmAC%2DAuxin0h%5FCTCF%5FLHH0157%5Fnovaseq%5Fpairs%2Ehic"

wget -O data/ChIA_PET_0h_Rep2.hic "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM5983414&format=file&file=GSM5983414%5FChIA%2DPET%5Fhg38%5FHCT116%2DRAD21%2DmAC%2DAuxin0h%5FCTCF%5FLHH0172%5Fnovaseq%5Fpairs%2Ehic"

wget -O data/ChIA_PET_6h_Rep1.hic "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM5983415&format=file&file=GSM5983415%5FChIA%2DPET%5Fhg38%5FHCT116%2DRAD21%2DmAC%2DAuxin6h%5FCTCF%5FLHH0158%5Fnovaseq%5Fpairs%2Ehic"

wget -O data/ChIA_PET_6h_Rep2.hic "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM5983416&format=file&file=GSM5983416%5FChIA%2DPET%5Fhg38%5FHCT116%2DRAD21%2DmAC%2DAuxin6h%5FCTCF%5FLHH0173%5Fnovaseq%5Fpairs%2Ehic"

# Download CTCF ChIP-seq data
wget -O data/CTCF_ChIP_HCT116_0h.bedgraph.gz "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM5983429&format=file&file=GSM5983429%5FCHH0060%2Eq30%2Enr%2Esorted%2Ebedgraph%2Egz"

wget -O data/CTCF_ChIP_HCT116_6h.bedgraph.gz "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM5983430&format=file&file=GSM5983430%5FCHH0061%2Eq30%2Enr%2Esorted%2Ebedgraph%2Egz"

# Download RAD21 ChIP-seq data
wget -O data/RAD21_ChIP_HCT116_0h.bedgraph.gz "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM5983425&format=file&file=GSM5983425%5FCHH0056%2Eq30%2Enr%2Esorted%2Ebedgraph%2Egz"

wget -O data/RAD21_ChIP_HCT116_6h.bedgraph.gz "https://www.ncbi.nlm.nih.gov/geo/download/?acc=GSM5983426&format=file&file=GSM5983426%5FCHH0057%2Eq30%2Enr%2Esorted%2Ebedgraph%2Egz"


# hic to mcool
hic2cool convert data/ChIA_PET_0h_Rep1.hic data/ChIA_PET_0h_Rep1.mcool &
hic2cool convert data/ChIA_PET_0h_Rep2.hic data/ChIA_PET_0h_Rep2.mcool &
hic2cool convert data/ChIA_PET_6h_Rep1.hic data/ChIA_PET_6h_Rep1.mcool &
hic2cool convert data/ChIA_PET_6h_Rep2.hic data/ChIA_PET_6h_Rep2.mcool &
wait

# bedgraph to bigwig
# conda install bioconda::ucsc-bedgraphtobigwig bioconda::ucsc-fetchchromsizes
fetchChromSizes hg38 > hg38.chrom.sizes
gunzip -k data/CTCF_ChIP_HCT116_0h.bedgraph.gz && gunzip -k data/CTCF_ChIP_HCT116_6h.bedgraph.gz
bedGraphToBigWig data/CTCF_ChIP_HCT116_0h.bedgraph hg38.chrom.sizes data/CTCF_ChIP_HCT116_0h.bw 
bedGraphToBigWig data/CTCF_ChIP_HCT116_6h.bedgraph hg38.chrom.sizes data/CTCF_ChIP_HCT116_6h.bw
gunzip -k data/RAD21_ChIP_HCT116_0h.bedgraph.gz && gunzip -k data/RAD21_ChIP_HCT116_6h.bedgraph.gz
bedGraphToBigWig data/RAD21_ChIP_HCT116_0h.bedgraph hg38.chrom.sizes data/RAD21_ChIP_HCT116_0h.bw
bedGraphToBigWig data/RAD21_ChIP_HCT116_6h.bedgraph hg38.chrom.sizes data/RAD21_ChIP_HCT116_6h.bw
```

## Train EpiFold model on ChIA-PET 0h data and predict on 6h data

```python
# Seq + ChIP (CTCF + RAD21)
# --bw_files tmp/chia_pet/data/CTCF_ChIP_HCT116_0h.bw,tmp/chia_pet/data/RAD21_ChIP_HCT116_0h.bw \
PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/chia_pet/data/ChIA_PET_0h_Rep1.mcool,tmp/chia_pet/data/ChIA_PET_0h_Rep2.mcool \
    --target_normalization log2 \
    --bw_files tmp/chia_pet/data/HCT116-RAD-mAC-auxin-0h-CTCF-ChIP-seq-Rep1.cpm.bw,tmp/chia_pet/data/HCT116-RAD-mAC-auxin-0h-RAD21-ChIP-seq-Rep1.cpm.bw \
    --window_size 2_000_000 --resolution 5_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/ChIA-PET/epifold_config.yaml \
    --output_dir tmp/chia_pet/EpiFold_HCT116_CTCF_RAD21 \
    --pearson_loss_weight 0

# Seq + RAD21 model
PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/chia_pet/data/ChIA_PET_0h_Rep1.mcool,tmp/chia_pet/data/ChIA_PET_0h_Rep2.mcool \
    --target_normalization log2 \
    --bw_files tmp/chia_pet/data/RAD21_ChIP_HCT116_0h.bw \
    --bw_transforms log \
    --window_size 2_000_000 --resolution 5_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/ChIA-PET/epifold_config.yaml \
    --output_dir tmp/chia_pet/EpiFold_HCT116_RAD21 \
    --pearson_loss_weight 0

# Sequence-only model
PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/chia_pet/data/ChIA_PET_0h_Rep1.mcool,tmp/chia_pet/data/ChIA_PET_0h_Rep2.mcool \
    --target_normalization log2 \
    --window_size 2_000_000 --resolution 5_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/ChIA-PET/epifold_config.yaml \
    --output_dir tmp/chia_pet/EpiFold_HCT116_Seq_Only \
    --pearson_loss_weight 0

python3 manuscript/src/preprocess.py --cool_file tmp/chia_pet/data/ChIA_PET_0h_Rep1.mcool --output_dir tmp/chia_pet/ChIA_PET_0h_Rep1_Preprocessed --span_size 2_000_000 --resolution 5_000 --step_size 500_000
```
