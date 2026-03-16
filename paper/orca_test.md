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

<<<<<<< HEAD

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
=======
## Train EpiFold on the same data as Orca

```bash
python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --span_size 1_000_000 --step_size 500_000 --resolution 1_000 \
    --output_dir tmp/orca/EpiFold/HFF_1MB_500K_1K_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --span_size 1_000_000 --step_size 200_000 --resolution 1_000 \
    --output_dir tmp/orca/EpiFold/HFF_1MB_200K_1K_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --span_size 1_000_000 --step_size 500_000 --resolution 4_000 \
    --output_dir tmp/orca/EpiFold/HFF_1MB_500K_4K_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --span_size 1_000_000 --step_size 250_000 --resolution 4_000 \
    --output_dir tmp/orca/EpiFold/HFF_1MB_250K_4K_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --span_size 1_000_000 --step_size 200_000 --resolution 4_000 \
    --output_dir tmp/orca/EpiFold/HFF_1MB_200K_4K_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --span_size 1_000_000 --step_size 100_000 --resolution 4_000 \
    --output_dir tmp/orca/EpiFold/HFF_1MB_100K_4K_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --span_size 1_000_000 --step_size 80_000 --resolution 4_000 \
    --output_dir tmp/orca/EpiFold/HFF_1MB_80K_4K_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --span_size 1_000_000 --step_size 40_000 --resolution 4_000 \
    --output_dir tmp/orca/EpiFold/HFF_1MB_40K_4K_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --span_size 1_000_000 --step_size 40_000 --resolution 1_000 \
    --output_dir tmp/orca/EpiFold/HFF_1MB_40K_1K_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
    --span_size 1_200_000 --step_size 200_000 --resolution 4_000 \
    --output_dir tmp/orca/EpiFold/H1ESC_1.2MB_200K_4K_preprocessed
    
python paper/src/preprocess.py \
    --cool_file tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
    --span_size 1_200_000 --step_size 200_000 --resolution 4_000 \
    --output_dir tmp/orca/EpiFold/H1ESC_1.2MB_200K_4K_preprocessed
```

## train epifold model

```bash
# 1_000_000 window size, 4000 resolution; output size: 250 x 250
srun -p gengpu  -A p32700 -t 2-00:00:00 --gres gpu:h100:2 -c 12 --mem 200G --ntasks-per-node=2 \
    -J Mar10_EpiFold_HFF_1MB \
    python paper/src/train.py \
    --intervals_file tmp/orca/EpiFold/HFF_1MB_4K_preprocessed/intervals.csv \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --batch_size 2 \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --target_min_clip -2 --target_max_clip 2 \
    --resolution 4000 --window_size 1000000 \
    --learning_rate 0.0003 --patience 15 \
    --max_epochs 100 --rc --max_seq_shift 15 --n_shifts_per_sample 0 \
    --model_params tmp/orca/EpiFold/Mar10/model_config_orca_test.yaml \
    --output_dir tmp/orca/EpiFold/Mar10/EpiFold_HFF_1MB

# 1_200_000 window size, 4000 resolution; output size: 250 x 250 (300 x 300 with crop 25 at each side)

srun -p gengpu  -A p32700 -t 2-00:00:00 --gres gpu:h100:2 -c 12 --mem 200G --ntasks-per-node=2 \
    -J Mar10_EpiFold_HFF_1MB \
    python paper/src/train.py \
    --intervals_file tmp/orca/EpiFold/HFF_1.2MB_4K_preprocessed/intervals.csv \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --batch_size 4 \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy \
    --target_crop_size 25 \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --resolution 4000 --window_size 1_200_000 \
    --learning_rate 0.0003 --patience 10 \
    --max_epochs 100 --rc --max_seq_shift 15 --n_shifts_per_sample 0 \
    --model_params tmp/orca/EpiFold/Mar10/model_config_orca_test_1.2MB.yaml \
    --output_dir tmp/orca/EpiFold/Mar10/EpiFold_HFF_1.2MB_test

srun -p gengpu  -A p32700 -t 2-00:00:00 --gres gpu:2 -c 12 --mem 200G --ntasks-per-node=2 \
    -J Mar10_EpiFold_HFF_1MB \
    python paper/src/train.py \
    --intervals_file tmp/orca/EpiFold/HFF_1.2MB_4K_preprocessed/intervals.csv \
    --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --batch_size 4 \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --resolution 4000 --window_size 1000000 \
    --learning_rate 0.0003 --patience 20 \
    --max_epochs 100 --rc --max_seq_shift 15 --n_shifts_per_sample 0 \
    --model_params tmp/orca/EpiFold/Mar10/model_config_orca_E12_gelu.yaml \
    --output_dir tmp/orca/EpiFold/Mar10/EpiFold_HFF_1MB_E12_gelu

srun -p gengpu  -A p32700 -t 2-00:00:00 --gres gpu:h100:4 -c 12 --mem 200G --ntasks-per-node=2 \
    -J Mar10_EpiFold_H1ESC_1MB \
    python paper/src/train.py \
    --intervals_file tmp/orca/EpiFold/H1ESC_1MB_4K_preprocessed/intervals.csv \
    --cool_file tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
    --batch_size 2 \
    --target_normalization log_ove --val_chroms chr8 --test_chroms chr9,chr10 \
    --target_min_clip -2 --target_max_clip 2 \
    --resolution 4000 --window_size 1000000 \
    --learning_rate 0.0003 --patience 15 \
    --max_epochs 100 --rc --max_seq_shift 15 --n_shifts_per_sample 2 \
    --model_params tmp/orca/EpiFold/Mar10/model_config_orca.yaml \
    --output_dir tmp/orca/EpiFold/Mar10/EpiFold_H1ESC_1MB
```
>>>>>>> d72d81d (Enhance EpiFold training and preprocessing scripts)
