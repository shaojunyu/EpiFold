# C.Origami Model Training & Evaluation

- **C.Origami code repo**: https://github.com/tanjimin/C.Origami
- **C.Origami paper**: https://www.nature.com/articles/s41587-022-01612-8

## Data & Model Details

| Item | Description |
| ------ | ------------- |
| **Dataset** | Two Hi-C datasets |
| **Cell lines** | IMR-90 and GM12878 (from Rao et al., 2014) |
| **Input modality** | DNA Seq + ATAC-Seq + CTCF ChIP-seq |
| **Input length** | 2MB |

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


- validation chromosomes: chr10
- test chromosomes: chr15

1. Generate genomic intervals for evaluation

```bash
```
