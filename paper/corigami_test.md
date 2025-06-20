# Compare the performance of Akita

- ref paper: [Cell-type-specific prediction of 3D chromatin organization enables high-throughput in silico genetic screening](https://www.nature.com/articles/s41587-022-01612-8)
- code repo: [C.Origami](https://github.com/tanjimin/C.Origami)

## Download the C.Origami dataset

- IMR90 cell-line
    - HiC data: [processed mcool file from 4DN](https://data.4dnucleome.org/experiment-set-replicates/4DNES1ZEJNRU/)
    - ATAC-seq data (from gtihub)
    - CTCF ChIP-seq data (from gtihub)

```bash
mkdir -p tmp/corigami/data
# Download IMR90 cell-line mcool file from 4DN website:
# https://data.4dnucleome.org/experiment-set-replicates/4DNES1ZEJNRU/

# download ATAC-seq & CTCF ChIP-seq data
wget -O tmp/corigami/data/corigami_data.tar.gz "https://zenodo.org/record/7226561/files/corigami_data.tar.gz?download=1"

tar -xzvf tmp/corigami/data/corigami_data.tar.gz -C tmp/corigami/data/
```

## Test our model on C.Origami dataset

### Mcool file preprocessing

```bash
python paper/src/preprocess.py --cool_file tmp/corigami/data/4DNFIJTOIGOI.mcool --resolution 5000 --span_size 2_100_000 --step_size 500_000 --output_dir tmp/corigami/data/epifold_preprocessed_5k
```

### Train the model

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 24 --mem 240G  -J corigami \
    python paper/src/train.py \
    --model_params paper/src/model_config_corigami.yaml \
    --intervals_file tmp/corigami/data/epifold_preprocessed_5k/intervals.csv \
    --cool_file tmp/corigami/data/4DNFIJTOIGOI.mcool \
    --bw_files tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw,tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw \
    --bw_transforms log,none \
    --output_dir tmp/corigami/EpiFold/IMR90_HiC_2MB_5 \
    --window_size 2_100_000

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:2 -c 24 --mem 240G  -J corigami \
    python paper/src/train.py \
    --model_params paper/src/model_config_corigami.yaml \
    --intervals_file tmp/corigami/data/epifold_preprocessed_5k/intervals.csv \
    --cool_file tmp/corigami/data/4DNFIJTOIGOI.mcool \
    --bw_files tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw,tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw \
    --output_dir tmp/corigami/EpiFold/IMR90_HiC_2MB_4 --devices 0,1 \
    --window_size 2_100_000
    
# --bw_transforms log,none \
```

4. C.Origami model prediction

```bash
export PYTHONPATH=$PYTHONPATH:`pwd`/tmp/corigami/code/src
for start in `cat tmp/corigami/EpiFold/IMR90_HiC_2MB_4/test.csv | grep chr11 | cut -f2 -d,`
do
    echo $start
    python tmp/corigami/code/src/corigami/inference/prediction.py \
     --out tmp/corigami/prediction/imr90 \
     --celltype imr90 \
     --model tmp/corigami/data/corigami_data/model_weights/corigami_base.ckpt \
     --seq tmp/corigami/data/corigami_data/data/hg38/dna_sequence \
     --ctcf tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw \
     --atac tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw \
     --chr chr11 --start $start
done



python tmp/corigami/code/src/corigami/inference/prediction.py \
 --out tmp/corigami/prediction/imr90 \
 --celltype imr90 \
 --model tmp/corigami/data/corigami_data/model_weights/corigami_base.ckpt \
 --seq tmp/corigami/data/corigami_data/data/hg38/dna_sequence \
 --ctcf tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw \
 --atac tmp/corigami/data/corigami_data/data/hg38/imr90/genomic_features/atac.bw \
 --chr chr11 --start 500000
```


## Test C.Origami model on our dataset

- [https://github.com/tanjimin/C.Origami](https://github.com/tanjimin/C.Origami)

## Setup Env

```bash
# add C.Origami to our code, repo, used for testing
git clone https://github.com/tanjimin/C.Origami.git tmp/corigami/code
cd tmp/corigami/code
git checkout e0c26c63623896cd666bcb6bd3ecf64196d73116 # lastest commit as of 2025
rm -rf .git

conda create -n corigami python=3.9
conda activate corigami
pip install torch==1.12.0 torchvision==0.13.0 pandas==1.3.0 matplotlib==3.3.2 pybigwig==0.3.18 omegaconf==2.1.1 tqdm==4.64.0

conda activate corigami
export PYTHONPATH=$PYTHONPATH:`pwd`/tmp/corigami/code/src

# preprocess H3K27ac data
python paper/C.Origami_test/src/corigami/preprocessing/cool2npy.py --no-balance paper/data/hichip/cool/DLD1-H3K27ac_231113.mcool paper/C.Origami_test/DLD1-H3K27ac/DLD1/hic_matrix

# preprocess H3K27me3 data
python paper/C.Origami_test/src/corigami/preprocessing/cool2npy.py --no-balance paper/data/hichip/cool/DLD1-H3K27me3_231108.mcool paper/C.Origami_test/DLD1-H3K27me3_data
```

- change the code paper/C.Origami_test/src/corigami/training/main.py

```python
genomic_features = {'ctcf_log2fc' : {'file_name' : 'ctcf_log2fc.bw',
                                             'norm' : None },
                            'atac' : {'file_name' : 'atac.bw',
                                             'norm' : 'log' }}
# ->
genomic_features = {
            "H3K27ac.bw": {"file_name": "H3K27ac.bw", "norm": None},
        }

# num_genomic_features = 2 -> num_genomic_features = 1
```

- train the model

```bash
python paper/C.Origami_test/src/corigami/training/main.py --data-root paper/data/corigami/corigami_data/data --num-gpu 1 --celltype imr90
python paper/C.Origami_test/src/corigami/training/main.py --data-root tmp/C.Origami_test/DLD1-H3K27ac --num-gpu 2 --celltype DLD1
```

- model prediction

```bash
# only the ctcf bigwig file is used for prediction, atac is just for placeholder
python paper/C.Origami_test/src/corigami/inference/prediction.py --out tmp/C.Origami_test/DLD1-H3K27ac/prediction --celltype DLD1 \
    --model checkpoints/models/epoch=9-step=2980.ckpt --seq tmp/C.Origami_test/DLD1-H3K27ac/hg38/dna_sequence --chr chr12 --start 77500000 \
    --ctcf tmp/C.Origami_test/DLD1-H3K27ac/hg38/DLD1/genomic_features/H3K27ac.bw \
    --atac tmp/C.Origami_test/DLD1-H3K27ac/hg38/DLD1/genomic_features/H3K27ac.bw
```
