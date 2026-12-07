#!/usr/bin/env bash
set -euo pipefail

cd /gpfs/projects/p32700/EpiFold
export MPLCONFIGDIR=/tmp/matplotlib-epifold-sjmpal011914-peak
export PYTHONPATH=src

/gpfs/projects/p32700/conda_envs/epifold/bin/python -u \
  -m epifold.training.train \
    --cool_files manuscript/data/SV_translocation/GSM5028226/GSM5028226_H3K27ac_HiChIP_SJMPAL011914_5kb.cool \
    --bw_files manuscript/data/SV_translocation/GSM5028226/GSM5028226_SJMPAL011914.coverage.bw,manuscript/data/SV_translocation/GSM5028226/GSM5028226_SJMPAL011914_loop_anchors.binary.bw \
    --bw_transforms log,none \
    --target_normalization log2 \
    --window_size 4000000 \
    --resolution 5000 \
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
    --val_chroms chr10 \
    --test_chroms chr11,chr12 \
    --model_params manuscript/SV-translocation/epifold_config_4m_5k.yaml \
    --hotspot_loss_weight 0 \
    --pearson_loss_weight 0 \
    --output_dir tmp/SV-translocation/GSM5028226/epifold_4m_5k_seq_h3k27ac_loop_anchor_scratch
