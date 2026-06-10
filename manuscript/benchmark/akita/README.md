# Akita Model Training & Evaluation

- **Akita code repo**: https://github.com/calico/basenji/tree/master/manuscripts/akita
- **Akita paper**: https://www.nature.com/articles/s41592-020-0958-x

## Data & Model Details

| Item | Description |
|------|-------------|
| **Dataset** | Two Micro-C datasets from the 4D Nucleome project |
| **Cell lines** | HFF and H1hESC |
| **Resolution** | 2048 |
| **Input window size** | 1048576 (2048 × 512) |
| **Prediction output size** | 448 × 448 (crop: 32 each side) |

> **Training configurations**: https://github.com/calico/basenji/tree/master/manuscripts/akita/data

## Environment Setup

> Some Python packages in the Akita repo are too old for CUDA 12 environments. Modified code for compatibility is provided.

```bash
mkdir -p tmp/akita
cd tmp/akita
git clone https://github.com/calico/basenji.git basenji

# update the environment.yml to use python 3.9 and tensorflow-gpu 2.8

conda create -n basenji python=3.9 tensorflow-gpu=2.8 -c default -c conda-forge -c nvidia
conda activate basenji
cd basenji
# conda env create -f environment.yml
# conda install tensorflow-gpu=2.8
pip install -r requirements.txt
python setup.py develop --no-deps

# Test installation
export BASENJIDIR=~/EpiFold/tmp/akita/basenji
export PATH=$BASENJIDIR/bin:$PATH
export PYTHONPATH=$BASENJIDIR:$PYTHONPATH
python -c "import basenji; print(basenji)"
```

## Training & Evaluation

1. `akita_training.ipynb`: Train the Akita model on the HFF cell line
2. `akita_pred.py`: Predict the contact maps on the test set (chr11 and chr12) using the trained model
3. Train EpiFold on the same training data and predict on the same test set
4. `akita_eval.ipynb`: Evaluate the predictions using Pearson correlation and distance correlation metrics

- Training EpiFold with the same configurations as Akita (except for the model architecture) to ensure a fair comparison.

```bash
conda activate epifold
PYTHONPATH=src python -m epifold.training.train \
  --cool_files tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool,tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
  --target_normalization akita \
  --window_size 1_048_576 \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --random_samples_per_epoch 3000 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/EpiFold_train_output \
  --pearson_loss_weight 1
# conda activate /projects/p32700/conda_envs/epifold
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
# PYTHONPATH=src python -m epifold.training.train \
#   --cool_files tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool,tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
#   --target_normalization akita \
#   --window_size 4_096_000 \
#   --resolution 2048 \
#   --target_crop_size 32 \
#   --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
#   --val_chroms chr10 --test_chroms chr11,chr12 \
#   --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#   --batch_size 1 \
#   --accumulate_grad_batches 4 \
#   --random_samples_per_epoch 3000 \
#   --model_params manuscript/benchmark/akita/epifold_config.yaml \
#   --output_dir tmp/akita/EpiFold_train_output_4_096_000 \
  # --pearson_loss_weight 1

# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
# PYTHONPATH=src python -m epifold.training.train \
#   --cool_files tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool,tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
#   --target_normalization akita \
#   --window_size 2_048_000 \
#   --resolution 2048 \
#   --target_crop_size 32 \
#   --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
#   --val_chroms chr10 --test_chroms chr11,chr12 \
#   --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#   --batch_size 2 \
#   --accumulate_grad_batches 2 \
#   --random_samples_per_epoch 3000 \
#   --model_params manuscript/benchmark/akita/epifold_config.yaml \
#   --output_dir tmp/akita/EpiFold_train_output_2_048_000 \
#   --pearson_loss_weight 1

# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
# PYTHONPATH=src python -m epifold.training.train \
#   --cool_files tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool,tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
#   --target_normalization akita \
#   --window_size 4_096_000 \
#   --resolution 2048 \
#   --target_crop_size 32 \
#   --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
#   --val_chroms chr10 --test_chroms chr11,chr12 \
#   --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#   --batch_size 1 \
#   --accumulate_grad_batches 2 \
#   --random_samples_per_epoch 2000 \
#   --model_params manuscript/benchmark/akita/epifold_config_opti.yaml \
#   --output_dir tmp/akita/EpiFold_train_output_4_096_000_opti \
#   --pearson_loss_weight 1
```

### Training with epi-tracks

```bash
# HFF cell line 4M window
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src python -m epifold.training.train \
  --cool_files tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
  --target_normalization akita \
  --window_size 4_096_000 \
  --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 1 \
  --accumulate_grad_batches 4 \
  --random_samples_per_epoch 3000 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/EpiFold_HFF_train_output_seq_chip_4M \
  --pearson_loss_weight 1

# H1ESC cell line 4M window
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src python -m epifold.training.train \
  --cool_files tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
  --target_normalization akita \
  --window_size 4_096_000 \
  --bw_files manuscript/data/H1ESC/H3K27ac_4DNFIRN137C9.bw,manuscript/data/H1ESC/CTCF_ENCFF332TNJ.bigWig,manuscript/data/H1ESC/H3K27me3_ENCFF671NVD.bigWig,manuscript/data/H1ESC/H3K36me3_ENCFF370UNF.bigWig,manuscript/data/H1ESC/H3K4me1_ENCFF396RXV.bigWig,manuscript/data/H1ESC/H3K4me3_ENCFF255CGD.bigWig,manuscript/data/H1ESC/H3K9me3_ENCFF350QBK.bigWig \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 1 \
  --accumulate_grad_batches 4 \
  --random_samples_per_epoch 3000 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/EpiFold_H1ESC_train_output_seq_chip_4M \
  --pearson_loss_weight 1

# HFF cell line 2M window
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src python -m epifold.training.train \
  --cool_files tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
  --target_normalization akita \
  --window_size 2_048_000 \
  --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 \
  --random_samples_per_epoch 3000 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/EpiFold_HFF_train_output_seq_chip_2M \
  --pearson_loss_weight 1

# H1ESC cell line 2M window
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src python -m epifold.training.train \
  --cool_files tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
  --target_normalization akita \
  --window_size 2_048_000 \
  --bw_files manuscript/data/H1ESC/H3K27ac_4DNFIRN137C9.bw,manuscript/data/H1ESC/CTCF_ENCFF332TNJ.bigWig,manuscript/data/H1ESC/H3K27me3_ENCFF671NVD.bigWig,manuscript/data/H1ESC/H3K36me3_ENCFF370UNF.bigWig,manuscript/data/H1ESC/H3K4me1_ENCFF396RXV.bigWig,manuscript/data/H1ESC/H3K4me3_ENCFF255CGD.bigWig,manuscript/data/H1ESC/H3K9me3_ENCFF350QBK.bigWig \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 \
  --random_samples_per_epoch 3000 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/EpiFold_H1ESC_train_output_seq_chip_2M \
  --pearson_loss_weight 1

# HFF cell line, 1M window
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src python -m epifold.training.train \
  --cool_files tmp/akita/data/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
  --target_normalization akita \
  --window_size 1_048_576 \
  --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 \
  --random_samples_per_epoch 3000 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/EpiFold_HFF_train_output_seq_chip_1M \
  --pearson_loss_weight 1

# H1ESC cell line, 1M window
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
PYTHONPATH=src python -m epifold.training.train \
  --cool_files tmp/akita/data/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
  --target_normalization akita \
  --window_size 1_048_576 \
  --bw_files manuscript/data/H1ESC/H3K27ac_4DNFIRN137C9.bw,manuscript/data/H1ESC/CTCF_ENCFF332TNJ.bigWig,manuscript/data/H1ESC/H3K27me3_ENCFF671NVD.bigWig,manuscript/data/H1ESC/H3K36me3_ENCFF370UNF.bigWig,manuscript/data/H1ESC/H3K4me1_ENCFF396RXV.bigWig,manuscript/data/H1ESC/H3K4me3_ENCFF255CGD.bigWig,manuscript/data/H1ESC/H3K9me3_ENCFF350QBK.bigWig \
  --resolution 2048 \
  --target_crop_size 32 \
  --rc_prob 0.5 --shift_prob 1 --max_seq_shift 100 \
  --val_chroms chr10 --test_chroms chr11,chr12 \
  --max_epochs 200 --patience 20 --learning_rate 0.0003 \
  --batch_size 4 \
  --random_samples_per_epoch 3000 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml \
  --output_dir tmp/akita/EpiFold_H1ESC_train_output_seq_chip_1M \
  --pearson_loss_weight 1
```

