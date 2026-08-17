# HCT116 Multi-modal EpiFold Training

Train EpiFold on HCT116 cell line using 6 chromatin-interaction assays, each with **epi+seq** (with the matching bigwig) and **seq-only** (DNA sequence only) models — **12 models per scale**. An additional cross-ChIP control uses the other five ChIP tracks while excluding the ChIP track matching each contact-map target.

## Key Parameters

| Parameter | Value |
|---|---|
| Window size | 4,000,000 bp (4 Mb) |
| Resolution | 5,000 bp (5 Kb) |
| Matrix size | 800 × 800 |
| Chromosome splits (fold0) | val=chr10, test=chr11,chr12 |
| Bigwig transforms | `log(x + 1)` |
| SLURM resources | `-p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G` |
| Training mode | Random sampling, 3000 samples/epoch |
| Target normalization | log2 |
| 4M model config | `manuscript/multi-modal/epifold_config_4m_5k.yaml` |
| 8M model config | `manuscript/multi-modal/epifold_config_8m_10k.yaml` |
| Pair features | `mean_absdiff` |
| Relative-position features | 32 |
| 4M encoder | 10 blocks; skip layers 5, 7, 9; RF 7,676 bp |
| 8M encoder | 11 blocks; skip layers 6, 8, 10; RF 15,356 bp |
| Decoder receptive field | 1,025 bins |
| Training loss | MSE |
| Augmentations | rc_prob=0.5, shift_prob=1, max_seq_shift=500 |

## Data: 6 Chromatin-interaction Assays on HCT116

| # | Mark | Data Type | Contact Map (target) | Bigwig (epi input) |
|---|---|---|---|---|
| 1 | H3K27ac | HiChIP | `manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool` | `manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw` |
| 2 | H3K27me3 | HiChIP | `manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool` | `manuscript/data/chipseq/bigwig/HCT116-H3K27me3_ENCFF824RFB.cpm.bw` |
| 3 | CTCF | ChIA-PET | `manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_5K.cool` | `manuscript/data/HCT116/ENCFF388PVO_HCT116_CTCF_ChIP-seq_FC.bigWig` |
| 4 | RNAP2 | ChIA-PET | `manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_5K.cool` | `manuscript/data/HCT116/ENCFF856HUR_POLR2A_ChIP-seq_FC.bigWig` |
| 5 | H3K4me3 | MC-ChIP | `manuscript/data/HCT116/GSM8900865_MC-ChIP_HCT116_H3K4me3_UT.mcool` | `manuscript/data/HCT116/ENCFF144ZRX_HCT116_H3K4me3_ChIP_Seq.bigWig` |
| 6 | RAD21 | ChIA-PET | `tmp/chia_pet/data/HCT116_RAD21_ChIA-PET_merged.mcool` | `tmp/chia_pet/data/HCT116-RAD-mAC-auxin-0h-RAD21-ChIP-seq-Rep1.cpm.bw` |

## Output Structure

```
tmp/multi-modal/models/v2/HCT116_4M_5K/
├── H3K27ac/
│   ├── seq_chip/          (EpiFold + H3K27ac bigwig)
│   ├── seq_only/          (DNA sequence only)
│   └── seq_other5_chip/   (sequence + the other 5 ChIP tracks)
├── H3K27me3/
│   ├── seq_chip/          (EpiFold + H3K27me3 bigwig)
│   ├── seq_only/
│   └── seq_other5_chip/
├── CTCF/
│   ├── seq_chip/          (EpiFold + CTCF bigwig)
│   ├── seq_only/
│   └── seq_other5_chip/
├── RNAP2/
│   ├── seq_chip/          (EpiFold + POLR2A bigwig)
│   ├── seq_only/
│   └── seq_other5_chip/
├── H3K4me3/
│   ├── seq_chip/          (EpiFold + H3K4me3 bigwig)
│   ├── seq_only/
│   └── seq_other5_chip/
└── RAD21/
    ├── seq_chip/          (EpiFold + RAD21 bigwig)
    ├── seq_only/
    └── seq_other5_chip/
```

## Training: All 12 Models (SLURM Parallel)

Activate conda env, then submit all 12 jobs:

```bash
conda activate /projects/p32700/conda_envs/epifold

mkdir -p tmp/multi-modal/models/v2/HCT116_4M_5K/{H3K27ac,H3K27me3,CTCF,RNAP2,H3K4me3,RAD21}/{seq_chip,seq_only}

# ── 1. H3K27ac ──
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_H3K27ac_sc" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27ac/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27ac/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_H3K27ac_so" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27ac/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27ac/seq_only &
sleep 1

# ── 2. H3K27me3 ──
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_H3K27me3_sc" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27me3/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27me3_ENCFF824RFB.cpm.bw \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27me3/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_H3K27me3_so" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27me3/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27me3/seq_only &
sleep 1

# ── 3. CTCF ──
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_CTCF_sc" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/CTCF/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF388PVO_HCT116_CTCF_ChIP-seq_FC.bigWig \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/CTCF/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_CTCF_so" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/CTCF/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/CTCF/seq_only &
sleep 1

# ── 4. RNAP2 ──
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_RNAP2_sc" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/RNAP2/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF856HUR_POLR2A_ChIP-seq_FC.bigWig \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/RNAP2/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_RNAP2_so" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/RNAP2/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/RNAP2/seq_only &
sleep 1

# ── 5. H3K4me3 ──
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_H3K4me3_sc" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/H3K4me3/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/GSM8900865_MC-ChIP_HCT116_H3K4me3_UT.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF144ZRX_HCT116_H3K4me3_ChIP_Seq.bigWig \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/H3K4me3/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_H3K4me3_so" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/H3K4me3/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/GSM8900865_MC-ChIP_HCT116_H3K4me3_UT.mcool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/H3K4me3/seq_only &
sleep 1

# ── 6. RAD21 ChIA-PET (RAD21 input) ──
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_RAD21_sc" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/RAD21/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files tmp/chia_pet/data/HCT116_RAD21_ChIA-PET_merged.mcool \
        --target_normalization log2 \
        --bw_files tmp/chia_pet/data/HCT116-RAD-mAC-auxin-0h-RAD21-ChIP-seq-Rep1.cpm.bw \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/RAD21/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_RAD21_so" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/RAD21/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files tmp/chia_pet/data/HCT116_RAD21_ChIA-PET_merged.mcool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/RAD21/seq_only &
sleep 1

wait
echo "All 12 HCT116 multi-modal jobs submitted."
```

## Cross-ChIP Control: Sequence + Other 5 ChIP Tracks (4M / 5K)

For each contact-map target, exclude its matching ChIP track and use all five
remaining ChIP tracks together. These six models use the same split, seed,
architecture, normalization, and optimization settings as the models above.
Each model has 9 input channels: 4 DNA channels plus 5 bigWig channels.

| Contact-map target | Five ChIP inputs |
|---|---|
| H3K27ac | H3K27me3, CTCF, POLR2A, H3K4me3, RAD21 |
| H3K27me3 | H3K27ac, CTCF, POLR2A, H3K4me3, RAD21 |
| CTCF | H3K27ac, H3K27me3, POLR2A, H3K4me3, RAD21 |
| RNAP2 | H3K27ac, H3K27me3, CTCF, H3K4me3, RAD21 |
| H3K4me3 | H3K27ac, H3K27me3, CTCF, POLR2A, RAD21 |
| RAD21 | H3K27ac, H3K27me3, CTCF, POLR2A, H3K4me3 |

```bash
conda activate /projects/p32700/conda_envs/epifold

MM_H3K27AC_BW=manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw
MM_H3K27ME3_BW=manuscript/data/chipseq/bigwig/HCT116-H3K27me3_ENCFF824RFB.cpm.bw
MM_CTCF_BW=manuscript/data/HCT116/ENCFF388PVO_HCT116_CTCF_ChIP-seq_FC.bigWig
MM_POLR2A_BW=manuscript/data/HCT116/ENCFF856HUR_POLR2A_ChIP-seq_FC.bigWig
MM_H3K4ME3_BW=manuscript/data/HCT116/ENCFF144ZRX_HCT116_H3K4me3_ChIP_Seq.bigWig
MM_RAD21_BW=tmp/chia_pet/data/HCT116-RAD-mAC-auxin-0h-RAD21-ChIP-seq-Rep1.cpm.bw

mkdir -p tmp/multi-modal/models/v2/HCT116_4M_5K/{H3K27ac,H3K27me3,CTCF,RNAP2,H3K4me3,RAD21}/seq_other5_chip

# H3K27ac contact map; exclude H3K27ac ChIP
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_H3K27ac_o5" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27ac/seq_other5_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
        --target_normalization log2 \
        --bw_files "$MM_H3K27ME3_BW,$MM_CTCF_BW,$MM_POLR2A_BW,$MM_H3K4ME3_BW,$MM_RAD21_BW" \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27ac/seq_other5_chip &
sleep 1

# H3K27me3 contact map; exclude H3K27me3 ChIP
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_H3K27me3_o5" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27me3/seq_other5_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool \
        --target_normalization log2 \
        --bw_files "$MM_H3K27AC_BW,$MM_CTCF_BW,$MM_POLR2A_BW,$MM_H3K4ME3_BW,$MM_RAD21_BW" \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/H3K27me3/seq_other5_chip &
sleep 1

# CTCF contact map; exclude CTCF ChIP
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_CTCF_o5" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/CTCF/seq_other5_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --bw_files "$MM_H3K27AC_BW,$MM_H3K27ME3_BW,$MM_POLR2A_BW,$MM_H3K4ME3_BW,$MM_RAD21_BW" \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/CTCF/seq_other5_chip &
sleep 1

# RNAP2 contact map; exclude POLR2A ChIP
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_RNAP2_o5" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/RNAP2/seq_other5_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --bw_files "$MM_H3K27AC_BW,$MM_H3K27ME3_BW,$MM_CTCF_BW,$MM_H3K4ME3_BW,$MM_RAD21_BW" \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/RNAP2/seq_other5_chip &
sleep 1

# H3K4me3 contact map; exclude H3K4me3 ChIP
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_H3K4me3_o5" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/H3K4me3/seq_other5_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/GSM8900865_MC-ChIP_HCT116_H3K4me3_UT.mcool \
        --target_normalization log2 \
        --bw_files "$MM_H3K27AC_BW,$MM_H3K27ME3_BW,$MM_CTCF_BW,$MM_POLR2A_BW,$MM_RAD21_BW" \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/H3K4me3/seq_other5_chip &
sleep 1

# RAD21 contact map; exclude RAD21 ChIP
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J "multi_RAD21_o5" \
    --output tmp/multi-modal/models/v2/HCT116_4M_5K/RAD21/seq_other5_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files tmp/chia_pet/data/HCT116_RAD21_ChIA-PET_merged.mcool \
        --target_normalization log2 \
        --bw_files "$MM_H3K27AC_BW,$MM_H3K27ME3_BW,$MM_CTCF_BW,$MM_POLR2A_BW,$MM_H3K4ME3_BW" \
        --bw_transforms log \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_4m_5k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_4M_5K/RAD21/seq_other5_chip &

wait
echo "All 6 other-five-ChIP control jobs finished."
```

## Create Output Directories First

```bash
mkdir -p tmp/multi-modal/models/v2/HCT116_4M_5K/{H3K27ac,H3K27me3,CTCF,RNAP2,H3K4me3,RAD21}/{seq_chip,seq_only}
mkdir -p tmp/multi-modal/models/v2/HCT116_8M_10K/{H3K27ac,H3K27me3,CTCF,RNAP2,H3K4me3,RAD21}/{seq_chip,seq_only}
```

---

## 8M / 10K Models

| Parameter | Value |
|---|---|
| Window size | 8,000,000 bp (8 Mb) |
| Resolution | 10,000 bp (10 Kb) |
| Matrix size | 800 × 800 |
| batch_size | 1 |
| accumulate_grad_batches | 2 |
| precision | bf16-mixed |
| SLURM resources | `-p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G` |

Data files (10K resolution):

| # | Mark | Contact Map (target) |
|---|---|---|
| 1 | H3K27ac | `manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool` (10K in mcool) |
| 2 | H3K27me3 | `manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool` (10K in mcool) |
| 3 | CTCF | `manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_10K.cool` |
| 4 | RNAP2 | `manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_10K.cool` |
| 5 | H3K4me3 | `manuscript/data/HCT116/GSM8900865_MC-ChIP_HCT116_H3K4me3_UT.mcool` |
| 6 | RAD21 | `tmp/chia_pet/data/HCT116_RAD21_ChIA-PET_merged.mcool` |

Bigwig files (same as 4M/5K):

| # | Mark | Bigwig |
|---|---|---|
| 1 | H3K27ac | `manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw` |
| 2 | H3K27me3 | `manuscript/data/chipseq/bigwig/HCT116-H3K27me3_ENCFF824RFB.cpm.bw` |
| 3 | CTCF | `manuscript/data/HCT116/ENCFF388PVO_HCT116_CTCF_ChIP-seq_FC.bigWig` |
| 4 | RNAP2 | `manuscript/data/HCT116/ENCFF856HUR_POLR2A_ChIP-seq_FC.bigWig` |
| 5 | H3K4me3 | `manuscript/data/HCT116/ENCFF144ZRX_HCT116_H3K4me3_ChIP_Seq.bigWig` |
| 6 | RAD21 | `tmp/chia_pet/data/HCT116-RAD-mAC-auxin-0h-RAD21-ChIP-seq-Rep1.cpm.bw` |

```bash
conda activate /projects/p32700/conda_envs/epifold

mkdir -p tmp/multi-modal/models/v2/HCT116_8M_10K/{H3K27ac,H3K27me3,CTCF,RNAP2,H3K4me3,RAD21}/{seq_chip,seq_only}

# ── 1. H3K27ac ──
srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_H3K27ac_sc" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/H3K27ac/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw \
        --bw_transforms log \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/H3K27ac/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_H3K27ac_so" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/H3K27ac/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/H3K27ac/seq_only &
sleep 1

# ── 2. H3K27me3 ──
srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_H3K27me3_sc" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/H3K27me3/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27me3_ENCFF824RFB.cpm.bw \
        --bw_transforms log \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/H3K27me3/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_H3K27me3_so" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/H3K27me3/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/H3K27me3/seq_only &
sleep 1

# ── 3. CTCF ──
srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_CTCF_sc" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/CTCF/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_10K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF388PVO_HCT116_CTCF_ChIP-seq_FC.bigWig \
        --bw_transforms log \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/CTCF/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_CTCF_so" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/CTCF/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_10K.cool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/CTCF/seq_only &
sleep 1

# ── 4. RNAP2 ──
srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_RNAP2_sc" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/RNAP2/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_10K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF856HUR_POLR2A_ChIP-seq_FC.bigWig \
        --bw_transforms log \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/RNAP2/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_RNAP2_so" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/RNAP2/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_10K.cool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/RNAP2/seq_only &
sleep 1

# ── 5. H3K4me3 ──
srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_H3K4me3_sc" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/H3K4me3/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/GSM8900865_MC-ChIP_HCT116_H3K4me3_UT.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF144ZRX_HCT116_H3K4me3_ChIP_Seq.bigWig \
        --bw_transforms log \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/H3K4me3/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_H3K4me3_so" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/H3K4me3/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/GSM8900865_MC-ChIP_HCT116_H3K4me3_UT.mcool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/H3K4me3/seq_only &
sleep 1

# ── 6. RAD21 ChIA-PET (RAD21 input) ──
srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_RAD21_sc" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/RAD21/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files tmp/chia_pet/data/HCT116_RAD21_ChIA-PET_merged.mcool \
        --target_normalization log2 \
        --bw_files tmp/chia_pet/data/HCT116-RAD-mAC-auxin-0h-RAD21-ChIP-seq-Rep1.cpm.bw \
        --bw_transforms log \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/RAD21/seq_chip &
sleep 1

srun -p gengpu -A p32700 -t 30:00:00 --gres gpu:a100:1 -c 16 --mem 120G \
    -J "m8_RAD21_so" \
    --output tmp/multi-modal/models/v2/HCT116_8M_10K/RAD21/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files tmp/chia_pet/data/HCT116_RAD21_ChIA-PET_merged.mcool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision bf16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config_8m_10k.yaml \
        --output_dir tmp/multi-modal/models/v2/HCT116_8M_10K/RAD21/seq_only &
sleep 1

wait
echo "All 12 HCT116 8M/10K multi-modal jobs submitted."
```

## Previous results

Results generated with the previous architecture are archived under `manuscript/multi-modal/results/old/`. New predictions and evaluation outputs should be written outside `old/`.

## Evaluation Plan (after training)

Compare performance across models using MSE, Pearson correlation, and SCC on test chromosomes (chr11, chr12):

```
scripts (TBD):
  01_predict.py      — load best checkpoints, predict on test set
  02_compute_metrics.py — compute MSE, Pearson, SCC per model
  03_plot_heatmaps.py — visualize predicted vs true contact maps
```

## Heatmap Visualization

Generate example heatmaps comparing predicted vs target contact maps for H3K27ac, H3K27me3, and CTCF models (4M/5K and 8M/10K):

```bash
PYTHONPATH=src python manuscript/multi-modal/03_plot_heatmaps.py
```

**Output:** PDF files in `manuscript/multi-modal/results/` with 2 rows x 3 columns layout:
- Row 1 (4M): Target | Seq-only Prediction | Seq+Chip Prediction
- Row 2 (8M): Target | Seq-only Prediction | Seq+Chip Prediction

**Settings:**
- Test intervals: 3 random 8Mb windows from chr11 and chr12
- Unified vmax per histone mark (currently vmax=3)
- SCC (Spearman Correlation Coefficient) shown for each prediction
- 4M models use center 4Mb of each 8Mb interval
