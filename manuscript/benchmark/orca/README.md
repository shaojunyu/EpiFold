# Compare the performance of EpiFold model and Orca model

- reference paper: [Sequence-based modeling of three-dimensional genome architecture from kilobase to chromosome scale](https://www.nature.com/articles/s41588-022-01065-4#code-availability)
- code repository: [Orca](https://github.com/jzhoulab/orca)

## environment setup

```bash

```

## Download the data used in the Orca paper

```bash
mkdir -p tmp/orca/data
wget https://zenodo.org/record/6234936/files/resources_core.tar.gz -O tmp/orca/data/resources_core.tar.gz
wget https://zenodo.org/record/6234936/files/resources_mcools.tar.gz -O tmp/orca/data/resources_mcools.tar.gz
wget https://zenodo.org/record/4594676/files/resources_extra.tar.gz -O tmp/orca/data/resources_extra.tar.gz

tar -xvzf tmp/orca/data/resources_core.tar.gz -C tmp/orca/data/
tar -xvzf tmp/orca/data/resources_mcools.tar.gz -C tmp/orca/data/
tar -xvzf tmp/orca/data/resources_extra.tar.gz -C tmp/orca/data/
```


## Train orca model

```bash
srun -p gengpu  -A p32700 -t 2-00:00:00 --gres gpu:2 -c 12 --mem 200G --ntasks-per-node=2 \
    -J EpiFold_HFF_1MB \
    python paper/src/train.py \
    --intervals_file tmp/orca/EpiFold/HFF_1MB_preprocessed/intervals.csv \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --batch_size 4 \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res1000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --resolution 1000 --window_size 1000000 \
    --learning_rate 0.0003 --patience 20 \
    --max_epochs 100 --rc --max_seq_shift 15 --n_shifts_per_sample 3 \
    --model_params tmp/orca/EpiFold/Mar9/model_config_orca.yaml \
    --output_dir tmp/orca/EpiFold/Mar9/EpiFold_HFF_1MB_2

srun -p gengpu  -A p32700 -t 2-00:00:00 --gres gpu:h100:2 -c 12 --mem 200G --ntasks-per-node=2 \
    -J EpiFold_H1ESC_1MB \
    python paper/src/train.py \
    --intervals_file tmp/orca/EpiFold/H1ESC_1MB_preprocessed/intervals.csv \
    --cool_file tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
    --batch_size 4 \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res1000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --resolution 1000 --window_size 1000000 \
    --learning_rate 0.0003 --patience 20 \
    --max_epochs 100 --rc --max_seq_shift 15 --n_shifts_per_sample 3 \
    --model_params tmp/orca/EpiFold/Mar9/model_config_orca.yaml \
    --output_dir tmp/orca/EpiFold/Mar9/EpiFold_H1ESC_1MB_2
```
