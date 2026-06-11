# Test the performance of orca model

- reference paper: [Sequence-based modeling of three-dimensional genome architecture from kilobase to chromosome scale](https://www.nature.com/articles/s41588-022-01065-4#code-availability)
- code repository: [Orca](https://github.com/jzhoulab/orca)

## environment setup

```bash
mkdir tmp/orca
cd tmp/orca
git clone https://github.com/jzhoulab/orca.git


conda create -n orca_env python=3.9
conda activate orca_env
pip install scikit-learn pandas matplotlib pygenometracks tqdm pyranges pybigwig docopt statsmodels pytabix plotly seaborn seqstr cooltools
pip install numpy==1.26 # downgrade numpy to avoid compatibility issues

# install selene dependency
git clone https://github.com/kathyxchen/selene.git
cd selene
git checkout custom_target_support
python setup.py build_ext --inplace
python setup.py install 

```

## Download the data used in the Orca paper

```bash
mkdir -p tmp/orca/data
wget https://zenodo.org/record/6234936/files/resources_core.tar.gz -O tmp/orca/data/resources_core.tar.gz
wget https://zenodo.org/record/6234936/files/resources_mcools.tar.gz -O tmp/orca/data/resources_mcools.tar.gz
# wget https://zenodo.org/record/4594676/files/resources_extra.tar.gz -O tmp/orca/data/resources_extra.tar.gz

tar -xvzf tmp/orca/data/resources_core.tar.gz -C tmp/orca/data/
tar -xvzf tmp/orca/data/resources_mcools.tar.gz -C tmp/orca/data/
# tar -xvzf tmp/orca/data/resources_extra.tar.gz -C tmp/orca/data/

cd tmp/orca
ln -s ../data/resources orca/resources
ln -s ../data/models orca/models
```

## Training & Evaluation

1. Generate genomic intervals for evaluation

```bash
python3 manuscript/src/preprocess.py --cool_file tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool --output_dir tmp/orca/preprocessed --span_size 1_000_000 --resolution 1_000 --step_size 200_000
cp tmp/orca/preprocessed/intervals.csv manuscript/benchmark/orca
```

1. Make predictions using the pre-trained orca model: `orca_pred.ipynb`

2. Train the EpiFold model using the exact same training data, fold split as the orca model:

- sequence-only model trained on both HFF and H1ESC data
- auxiliary-feature model trained on HFF data
- auxiliary-feature model trained on H1ESC data

```bash
PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool,tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy,tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --window_size 1_000_000 --resolution 4_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/benchmark/orca/epifold_config.yaml \
    --output_dir tmp/orca/epifold_seq_only_model \
    --pearson_loss_weight 1
# HFF Aux 1M model
PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --window_size 1_000_000 --resolution 4_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --model_params manuscript/benchmark/orca/epifold_config.yaml \
    --output_dir tmp/orca/EpiFold_HFF_aux_model \
    --pearson_loss_weight 1 \
    --orca_aux_bed_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.gz \
    --orca_aux_features_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.features

PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --window_size 1_000_000 --resolution 4_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --model_params manuscript/benchmark/orca/epifold_config.yaml \
    --output_dir tmp/orca/EpiFold_H1ESC_aux_model \
    --pearson_loss_weight 1 \
    --orca_aux_bed_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.gz \
    --orca_aux_features_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.features

# Epi 4M Model
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "Orca_4M_HFF_seq_chip" \
    env PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --window_size 4_000_000 --resolution 4_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --model_params manuscript/benchmark/orca/epifold_config.yaml \
    --output_dir tmp/orca/EpiFold_HFF_aux_model_4M \
    --pearson_loss_weight 1 \
    --orca_aux_bed_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.gz \
    --orca_aux_features_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.features

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "Orca_4M_H1ESC_seq_chip" \
    env PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --window_size 4_000_000 --resolution 4_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --model_params manuscript/benchmark/orca/epifold_config.yaml \
    --output_dir tmp/orca/EpiFold_H1ESC_aux_model_4M \
    --pearson_loss_weight 1 \
    --orca_aux_bed_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.gz \
    --orca_aux_features_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.features

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "Orca_4M_H1ESC_seq_chip" \
    env PYTHONPATH=src python -m epifold.training.train \
    --cool_files tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
    --target_normalization orca \
    --orca_expected_npy tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy \
    --val_chroms chr8 --test_chroms chr9,chr10 \
    --window_size 4_000_000 --resolution 4_000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --model_params manuscript/benchmark/orca/epifold_config2.yaml \
    --output_dir tmp/orca/EpiFold_H1ESC_aux_model_4M_64_pos_embedding \
    --pearson_loss_weight 1 \
    --orca_aux_bed_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.gz \
    --orca_aux_features_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.features

# srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:1 --constraint="sxm" -c 16 --mem 120G \
#     -J "Orca_1M_HFF_seq_chip" \
#     env PYTHONPATH=src python -m epifold.training.train \
#         --cool_files tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
#         --target_normalization orca \
#         --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy \
#         --val_chroms chr8 --test_chroms chr9,chr10 \
#         --window_size 1_000_000 --resolution 4_000 \
#         --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
#         --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#         --random_samples_per_epoch 3000 \
#         --batch_size 2 \
#         --model_params manuscript/benchmark/orca/epifold_config.yaml \
#         --output_dir tmp/orca/EpiFold_HFF_aux_model_1M \
#         --pearson_loss_weight 1 \
#         --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
#         --orca_aux_bed_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.gz \
#         --orca_aux_features_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.features

# srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:1 --constraint="sxm" -c 16 --mem 120G \
#     -J "Orca_1M_H1ESC_seq_chip" \
#     env PYTHONPATH=src python -m epifold.training.train \
#         --cool_files tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
#         --target_normalization orca \
#         --orca_expected_npy tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy \
#         --val_chroms chr8 --test_chroms chr9,chr10 \
#         --window_size 1_000_000 --resolution 4_000 \
#         --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
#         --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#         --random_samples_per_epoch 3000 \
#         --batch_size 2 \
#         --model_params manuscript/benchmark/orca/epifold_config.yaml \
#         --output_dir tmp/orca/EpiFold_H1ESC_aux_model_1M \
#         --pearson_loss_weight 1 \
#         --bw_files manuscript/data/H1ESC/H3K27ac_4DNFIRN137C9.bw,manuscript/data/H1ESC/CTCF_ENCFF332TNJ.bigWig,manuscript/data/H1ESC/H3K27me3_ENCFF671NVD.bigWig,manuscript/data/H1ESC/H3K36me3_ENCFF370UNF.bigWig,manuscript/data/H1ESC/H3K4me1_ENCFF396RXV.bigWig,manuscript/data/H1ESC/H3K4me3_ENCFF255CGD.bigWig,manuscript/data/H1ESC/H3K9me3_ENCFF350QBK.bigWig \
#         --orca_aux_bed_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.gz \
#         --orca_aux_features_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.features

# srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:1 --constraint="sxm" -c 16 --mem 120G \
#     -J "Orca_1M_H1ESC_seq_chip" \
#     env PYTHONPATH=src python -m epifold.training.train \
#         --cool_files tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
#         --target_normalization orca \
#         --orca_expected_npy tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy \
#         --val_chroms chr8 --test_chroms chr9,chr10 \
#         --window_size 1_000_000 --resolution 4_000 \
#         --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
#         --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#         --random_samples_per_epoch 3000 \
#         --batch_size 2 \
#         --model_params manuscript/benchmark/orca/epifold_config.yaml \
#         --output_dir tmp/orca/EpiFold_H1ESC_chip_model_1M \
#         --pearson_loss_weight 1 \
#         --bw_files manuscript/data/H1ESC/H3K27ac_4DNFIRN137C9.bw,manuscript/data/H1ESC/CTCF_ENCFF332TNJ.bigWig,manuscript/data/H1ESC/H3K27me3_ENCFF671NVD.bigWig,manuscript/data/H1ESC/H3K36me3_ENCFF370UNF.bigWig,manuscript/data/H1ESC/H3K4me1_ENCFF396RXV.bigWig,manuscript/data/H1ESC/H3K4me3_ENCFF255CGD.bigWig,manuscript/data/H1ESC/H3K9me3_ENCFF350QBK.bigWig
        
# srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:1 --constraint="sxm" -c 16 --mem 120G \
#     -J "Orca_8M_HFF_seq_chip" \
#     env PYTHONPATH=src python -m epifold.training.train \
#         --cool_files tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool \
#         --target_normalization orca \
#         --orca_expected_npy tmp/orca/data/resources/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy \
#         --val_chroms chr8 --test_chroms chr9,chr10 \
#         --window_size 8_000_000 --resolution 4_000 \
#         --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
#         --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#         --random_samples_per_epoch 3000 \
#         --batch_size 1 \
#         --accumulate_grad_batches 2 \
#         --model_params manuscript/benchmark/orca/epifold_config.yaml \
#         --model_params manuscript/benchmark/orca/epifold_config.yaml \
#         --output_dir tmp/orca/EpiFold_HFF_aux_model_8M \
#         --pearson_loss_weight 1 \
#         --orca_aux_bed_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.gz \
#         --orca_aux_features_file tmp/orca/data/resources/hff/hff.hg38.bed.sorted.features

# srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:1 --constraint="sxm" -c 16 --mem 120G \
#     -J "Orca_8M_H1ESC_seq_chip" \
#     env PYTHONPATH=src python -m epifold.training.train \
#         --cool_files tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool \
#         --target_normalization orca \
#         --orca_expected_npy tmp/orca/data/resources/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy \
#         --val_chroms chr8 --test_chroms chr9,chr10 \
#         --window_size 8_000_000 --resolution 4_000 \
#         --rc_prob 0.5 --shift_prob 1 --max_seq_shift 400 \
#         --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#         --random_samples_per_epoch 3000 \
#         --batch_size 1 \
#         --accumulate_grad_batches 2 \
#         --model_params manuscript/benchmark/orca/epifold_config.yaml \
#         --output_dir tmp/orca/EpiFold_H1ESC_aux_model_8M \
#         --pearson_loss_weight 1 \
#         --orca_aux_bed_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.gz \
#         --orca_aux_features_file tmp/orca/data/resources/h1esc/h1esc.hg38.bed.sorted.features
```
