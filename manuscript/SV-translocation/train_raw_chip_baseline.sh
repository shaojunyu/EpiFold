#!/usr/bin/env bash
set -euo pipefail

cd /gpfs/projects/p32700/EpiFold

export MPLCONFIGDIR=/tmp/matplotlib-epifold-raw-chip
export PYTHONPATH=src
# The existing two-GPU Slurm allocation exposes both devices to the cgroup but
# its default job step sets CUDA_VISIBLE_DEVICES=0. Restore both logical GPUs.
export CUDA_VISIBLE_DEVICES=0,1

/gpfs/projects/p32700/conda_envs/epifold/bin/python -u \
  -m epifold.training.train \
    --cool_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_H3K27ac_HiChIP_SJALL068279_5kb.cool \
    --bw_files manuscript/data/SV_translocation/GSM5028224/GSM5028224_SJALL068279_D1.coverage.bw \
    --bw_transforms none \
    --target_normalization log2 \
    --window_size 4000000 \
    --resolution 5000 \
    --val_chroms chr10 \
    --test_chroms chr11,chr12 \
    --rc_prob 0.5 \
    --shift_prob 1 \
    --max_seq_shift 200 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --learning_rate 0.0003 \
    --weight_decay 0.01 \
    --warmup_epochs 5 \
    --max_epochs 200 \
    --patience 15 \
    --num_workers 10 \
    --devices 0,1 \
    --precision bf16-mixed \
    --seed 42 \
    --model_params manuscript/SV-translocation/epifold_config_4m_5k.yaml \
    --output_dir tmp/SV-translocation/GSM5028224/epifold_4m_5k_seq_h3k27ac_raw_shift200
