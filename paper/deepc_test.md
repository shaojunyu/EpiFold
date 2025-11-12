# Compare the performance of DeepC

- reference paper: [DeepC: predicting 3D genome folding using megabase-scale transfer learning](https://www.nature.com/articles/s41592-020-0960-3)
- code repository: [DeepC](https://github.com/rschwess/deepC)

## Download the data used in the DeepC paper

- ref: [DeepC models directory](https://github.com/rschwess/deepC/tree/master/models)

All the data used in the DeepC paper is obtained from the Rao et al. 2014 paper - [GSE63525](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63525)

To perform the comparison, we will use the a subset of the data used in the DeepC paper:

- 3 human HiC datasets will be used here:

| Genome   | cell line | HiC file from GEO (GSE63525) | DeepC model (5Kb) |
|----------|-----------|------------------------------|-------------------|
| hg19     | GM12878   | GSE63525_GM12878_insitu_primary+replicate_combined.hic | GM12878_combined |
| hg19     | K562      | GSE63525_K562_combined.hic | K562 |
| hg19     | IMR90     | GSE63525_IMR90_combined.hic | IMR90 |

- download the HiC files from GEO and convert them to `cool` format using `hic2cool` tool

```bash
mkdir -p tmp/deepc/data/hic_files
wget -O tmp/deepc/data/hic_files/GSE63525_GM12878_insitu_primary+replicate_combined.hic "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63525/suppl/GSE63525%5FGM12878%5Finsitu%5Fprimary%2Breplicate%5Fcombined.hic"

wget -O tmp/deepc/data/hic_files/GSE63525_K562_combined.hic "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63525/suppl/GSE63525%5FK562%5Fcombined.hic"

wget -O tmp/deepc/data/hic_files/GSE63525_IMR90_combined.hic "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63525/suppl/GSE63525%5FIMR90%5Fcombined.hic"

pip install hic2cool
mkdir -p tmp/deepc/data/cool_files
hic2cool convert -r 5000 -p 20 tmp/deepc/data/hic_files/GSE63525_IMR90_combined.hic tmp/deepc/data/cool_files/GSE63525_IMR90_combined_5kb.cool

hic2cool convert -r 5000 -p 20 tmp/deepc/data/hic_files/GSE63525_GM12878_insitu_primary+replicate_combined.hic tmp/deepc/data/cool_files/GSE63525_GM12878_insitu_primary+replicate_combined_5kb.cool

hic2cool convert -r 5000 -p 20 tmp/deepc/data/hic_files/GSE63525_K562_combined.hic tmp/deepc/data/cool_files/GSE63525_K562_combined_5kb.cool

```

## Train our model on the same data

- preprocess the data

```bash
mkdir -p tmp/deepc/data/preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/deepc/data/cool_files/GSE63525_IMR90_combined_5kb.cool \
    --span_size 2_000_000 --step_size 500_000 \
    --output_dir tmp/deepc/data/preprocessed/IMR90_2MB_preprocessed
python paper/src/preprocess.py \
    --cool_file tmp/deepc/data/cool_files/GSE63525_GM12878_insitu_primary+replicate_combined_5kb.cool \
    --span_size 2_000_000 --step_size 500_000 \
    --output_dir tmp/deepc/data/preprocessed/GM12878_2MB_preprocessed
python paper/src/preprocess.py \
    --cool_file tmp/deepc/data/cool_files/GSE63525_K562_combined_5kb.cool \
    --span_size 2_000_000 --step_size 500_000 \
    --output_dir tmp/deepc/data/preprocessed/K562_2MB_preprocessed
```
