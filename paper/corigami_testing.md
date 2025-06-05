# Test C.Origami model on our dataset

- [https://github.com/tanjimin/C.Origami](https://github.com/tanjimin/C.Origami)

```bash
cd tmp
git clone https://github.com/tanjimin/C.Origami.git

conda activate corigami
export PYTHONPATH=$PYTHONPATH:/home/syu/data1/EpiFold/tmp/C.Origami/src

# preprocess H3K27ac data
python tmp/C.Origami/src/corigami/preprocessing/cool2npy.py --no-balance paper/data/hichip/cool/DLD1-H3K27ac_231113.mcool tmp/C.Origami_test/DLD1-H3K27ac/DLD1/hic_matrix

# preprocess H3K27me3 data
python tmp/C.Origami/src/corigami/preprocessing/cool2npy.py --no-balance paper/data/hichip/cool/DLD1-H3K27me3_231108.mcool tmp/C.Origami_test/DLD1-H3K27me3_data
```

- change the code tmp/C.Origami/src/corigami/training/main.py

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

```bash
python tmp/C.Origami/src/corigami/training/main.py --data-root tmp/C.Origami_test/DLD1-H3K27ac --num-gpu 1 --celltype DLD1
```

## Test our model on C.Origami dataset

1. Download IMR90 cell-line mcool file from 4DN website: [https://data.4dnucleome.org/experiment-set-replicates/4DNES1ZEJNRU/](https://data.4dnucleome.org/experiment-set-replicates/4DNES1ZEJNRU/)

2. Mcool file preprocessing

```bash
python paper/src/preprocess.py --mcool_file paper/data/corigami/4DNFIJTOIGOI.mcool --resolution 5000 --span_size 2_000_000 --step_size 500_000 --output_dir paper/data/corigami/IMR90_HiC_2MB
```

3. Train the model

```bash
python paper/src/train.py \
    --model_params paper/src/model_config.yaml \
    --intervals_file paper/data/corigami/IMR90_HiC_2MB/intervals.csv \
    --mcool_file paper/data/corigami/4DNFIJTOIGOI.mcool \
    --bw_files paper/data/corigami/corigami_data/data/hg38/imr90/genomic_features/atac.bw,paper/data/corigami/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw \
    --output_dir tmp/experiment/IMR90_Seq_HiC_2MB \
    --window_size 2_000_000
```

4. C.Origami model prediction

```bash
python C.Origami/src/corigami/inference/prediction.py --out xx --celltype imr90  --model ../paper/data/corigami/corigami_data/model_weights/corigami_base.ckpt --seq ../paper/data/corigami/corigami_data/data/hg38/dna_sequence --ctcf ../paper/data/corigami/corigami_data/data/hg38/imr90/genomic_features/ctcf_log2fc.bw --atac ../paper/data/corigami/corigami_data/data/hg38/imr90/genomic_features/atac.bw --chr chr12 --start 77500000
```
