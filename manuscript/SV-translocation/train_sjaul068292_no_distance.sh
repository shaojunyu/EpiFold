#!/usr/bin/env bash
set -euo pipefail

cd /gpfs/projects/p32700/EpiFold

export MPLCONFIGDIR=/tmp/matplotlib-epifold-sjaul068292-no-distance
export PYTHONPATH=src

/gpfs/projects/p32700/conda_envs/epifold/bin/python -u \
  -m epifold.training.train \
    --cool_files manuscript/data/SV_translocation/GSM5028225/GSM5028225_H3K27ac_HiChIP_SJAUL068292_5kb.cool \
    --bw_files manuscript/data/SV_translocation/GSM5028225/GSM5028225_SJAUL068292_D1.coverage.bw \
    --bw_transforms log \
    --target_normalization log2 \
    --window_size 4000000 \
    --resolution 5000 \
    --rc_prob 0.5 \
    --shift_prob 1 \
    --max_seq_shift 200 \
    --random_samples_per_epoch 3000 \
    --batch_size 2 \
    --learning_rate 0.00003 \
    --weight_decay 0.01 \
    --warmup_epochs 2 \
    --max_epochs 30 \
    --patience 8 \
    --num_workers 10 \
    --devices 0,1 \
    --precision bf16-mixed \
    --seed 42 \
    --val_chroms chr10 \
    --test_chroms chr11 \
    --model_params manuscript/SV-translocation/epifold_config_4m_5k_no_distance.yaml \
    --init_checkpoint tmp/SV-translocation/GSM5028225/no_distance_warmstart.ckpt \
    --hotspot_loss_weight 0 \
    --pearson_loss_weight 0 \
    --output_dir tmp/SV-translocation/GSM5028225/epifold_4m_5k_no_distance_finetune_qgpu2004_2gpu
