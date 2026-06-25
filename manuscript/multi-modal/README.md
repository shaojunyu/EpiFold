# HCT116 Multi-modal EpiFold Training

Train EpiFold on HCT116 cell line using 5 different epigenetic marks, each with **epi+seq** (with bigwig) and **seq-only** (DNA sequence only) models — **10 models total**.

## Key Parameters

| Parameter | Value |
|---|---|
| Window size | 4,000,000 bp (4 Mb) |
| Resolution | 5,000 bp (5 Kb) |
| Matrix size | 800 × 800 |
| Chromosome splits (fold0) | val=chr10, test=chr11,chr12 |
| Bigwig transforms | None (raw signal) |
| SLURM resources | `-p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G` |
| Training mode | Random sampling, 3000 samples/epoch |
| Target normalization | log2 |
| Model config | `manuscript/multi-modal/epifold_config.yaml` |
| Augmentations | rc_prob=0.5, shift_prob=1, max_seq_shift=500 |

## Data: 5 Epigenetic Marks on HCT116

| # | Mark | Data Type | Contact Map (target) | Bigwig (epi input) |
|---|---|---|---|---|
| 1 | H3K27ac | HiChIP | `manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool` | `manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw` |
| 2 | H3K27me3 | HiChIP | `manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool` | `manuscript/data/chipseq/bigwig/HCT116-H3K27me3_ENCFF824RFB.cpm.bw` |
| 3 | CTCF | ChIA-PET | `manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_5K.cool` | `manuscript/data/HCT116/ENCFF388PVO_HCT116_CTCF_ChIP-seq_FC.bigWig` |
| 4 | RNAP2 | ChIA-PET | `manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_5K.cool` | `manuscript/data/HCT116/ENCFF856HUR_POLR2A_ChIP-seq_FC.bigWig` |
| 5 | H3K4me1 | HiChIP | `manuscript/data/HCT116/GSM5904706_HCT116_Control_H3K4me1.contact_map_5K.cool` | `manuscript/data/HCT116/GSM5904685_HCT116_Control_H3K4me1_rep1.bw` |

## Output Structure

```
tmp/multi-modal/HCT116/
├── H3K27ac/
│   ├── seq_chip/          (EpiFold + H3K27ac bigwig)
│   └── seq_only/          (DNA sequence only)
├── H3K27me3/
│   ├── seq_chip/          (EpiFold + H3K27me3 bigwig)
│   └── seq_only/
├── CTCF/
│   ├── seq_chip/          (EpiFold + CTCF bigwig)
│   └── seq_only/
├── RNAP2/
│   ├── seq_chip/          (EpiFold + POLR2A bigwig)
│   └── seq_only/
└── H3K4me1/
    ├── seq_chip/          (EpiFold + H3K4me1 bigwig)
    └── seq_only/
```

## Training: All 10 Models (SLURM Parallel)

Activate conda env, then submit all 10 jobs:

```bash
conda activate /projects/p32700/conda_envs/epifold

# ── 1. H3K27ac ──
srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_H3K27ac_sc" \
    --output tmp/multi-modal/HCT116/H3K27ac/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/H3K27ac/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_H3K27ac_so" \
    --output tmp/multi-modal/HCT116/H3K27ac/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/H3K27ac/seq_only \
        --pearson_loss_weight 0 &
sleep 1

# ── 2. H3K27me3 ──
srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_H3K27me3_sc" \
    --output tmp/multi-modal/HCT116/H3K27me3/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27me3_ENCFF824RFB.cpm.bw \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/H3K27me3/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_H3K27me3_so" \
    --output tmp/multi-modal/HCT116/H3K27me3/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/H3K27me3/seq_only \
        --pearson_loss_weight 0 &
sleep 1

# ── 3. CTCF ──
srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_CTCF_sc" \
    --output tmp/multi-modal/HCT116/CTCF/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF388PVO_HCT116_CTCF_ChIP-seq_FC.bigWig \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/CTCF/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_CTCF_so" \
    --output tmp/multi-modal/HCT116/CTCF/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/CTCF/seq_only \
        --pearson_loss_weight 0 &
sleep 1

# ── 4. RNAP2 ──
srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_RNAP2_sc" \
    --output tmp/multi-modal/HCT116/RNAP2/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF856HUR_POLR2A_ChIP-seq_FC.bigWig \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/RNAP2/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_RNAP2_so" \
    --output tmp/multi-modal/HCT116/RNAP2/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_5K.cool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/RNAP2/seq_only \
        --pearson_loss_weight 0 &
sleep 1

# ── 5. H3K4me1 ──
srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_H3K4me1_sc" \
    --output tmp/multi-modal/HCT116/H3K4me1/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/GSM5904706_HCT116_Control_H3K4me1.contact_map_5K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/GSM5904685_HCT116_Control_H3K4me1_rep1.bw \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/H3K4me1/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 2-00:00:00 --gres gpu:h100:1 -c 12 --mem 80G \
    -J "multi_H3K4me1_so" \
    --output tmp/multi-modal/HCT116/H3K4me1/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/GSM5904706_HCT116_Control_H3K4me1.contact_map_5K.cool \
        --target_normalization log2 \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116/H3K4me1/seq_only \
        --pearson_loss_weight 0 &
sleep 1

wait
echo "All 10 HCT116 multi-modal jobs submitted."
```

## Create Output Directories First

```bash
mkdir -p tmp/multi-modal/HCT116/{H3K27ac,H3K27me3,CTCF,RNAP2,H3K4me1}/{seq_chip,seq_only}
mkdir -p tmp/multi-modal/HCT116_8M_10K/{H3K27ac,H3K27me3,CTCF,RNAP2,H3K4me1}/{seq_chip,seq_only}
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
| precision | 16-mixed |
| SLURM resources | `-p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G` |

Data files (10K resolution):

| # | Mark | Contact Map (target) |
|---|---|---|
| 1 | H3K27ac | `manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool` (10K in mcool) |
| 2 | H3K27me3 | `manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool` (10K in mcool) |
| 3 | CTCF | `manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_10K.cool` |
| 4 | RNAP2 | `manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_10K.cool` |
| 5 | H3K4me1 | `manuscript/data/HCT116/GSM5904706_HCT116_Control_H3K4me1.contact_map_10K.cool` |

Bigwig files (same as 4M/5K):

| # | Mark | Bigwig |
|---|---|---|
| 1 | H3K27ac | `manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw` |
| 2 | H3K27me3 | `manuscript/data/chipseq/bigwig/HCT116-H3K27me3_ENCFF824RFB.cpm.bw` |
| 3 | CTCF | `manuscript/data/HCT116/ENCFF388PVO_HCT116_CTCF_ChIP-seq_FC.bigWig` |
| 4 | RNAP2 | `manuscript/data/HCT116/ENCFF856HUR_POLR2A_ChIP-seq_FC.bigWig` |
| 5 | H3K4me1 | `manuscript/data/HCT116/GSM5904685_HCT116_Control_H3K4me1_rep1.bw` |

```bash
conda activate /projects/p32700/conda_envs/epifold

# ── 1. H3K27ac ──
srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_H3K27ac_sc" \
    --output tmp/multi-modal/HCT116_8M_10K/H3K27ac/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/H3K27ac/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_H3K27ac_so" \
    --output tmp/multi-modal/HCT116_8M_10K/H3K27ac/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/H3K27ac/seq_only \
        --pearson_loss_weight 0 &
sleep 1

# ── 2. H3K27me3 ──
srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_H3K27me3_sc" \
    --output tmp/multi-modal/HCT116_8M_10K/H3K27me3/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool \
        --target_normalization log2 \
        --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27me3_ENCFF824RFB.cpm.bw \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/H3K27me3/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_H3K27me3_so" \
    --output tmp/multi-modal/HCT116_8M_10K/H3K27me3/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/hichip/cool/HCT116-H3K27me3_240126.mcool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/H3K27me3/seq_only \
        --pearson_loss_weight 0 &
sleep 1

# ── 3. CTCF ──
srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_CTCF_sc" \
    --output tmp/multi-modal/HCT116_8M_10K/CTCF/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_10K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF388PVO_HCT116_CTCF_ChIP-seq_FC.bigWig \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/CTCF/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_CTCF_so" \
    --output tmp/multi-modal/HCT116_8M_10K/CTCF/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFI64T1MDG_HCT116_CTCF_ChIA-PET_10K.cool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/CTCF/seq_only \
        --pearson_loss_weight 0 &
sleep 1

# ── 4. RNAP2 ──
srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_RNAP2_sc" \
    --output tmp/multi-modal/HCT116_8M_10K/RNAP2/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_10K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/ENCFF856HUR_POLR2A_ChIP-seq_FC.bigWig \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/RNAP2/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_RNAP2_so" \
    --output tmp/multi-modal/HCT116_8M_10K/RNAP2/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/4DNFIN6U7MPI_HCT116_RNAPII_ChIA-PET_10K.cool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/RNAP2/seq_only \
        --pearson_loss_weight 0 &
sleep 1

# ── 5. H3K4me1 ──
srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_H3K4me1_sc" \
    --output tmp/multi-modal/HCT116_8M_10K/H3K4me1/seq_chip.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/GSM5904706_HCT116_Control_H3K4me1.contact_map_10K.cool \
        --target_normalization log2 \
        --bw_files manuscript/data/HCT116/GSM5904685_HCT116_Control_H3K4me1_rep1.bw \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/H3K4me1/seq_chip \
        --pearson_loss_weight 0 &
sleep 1

srun -p b1227 -A b1227 -t 30:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J "m8_H3K4me1_so" \
    --output tmp/multi-modal/HCT116_8M_10K/H3K4me1/seq_only.log \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files manuscript/data/HCT116/GSM5904706_HCT116_Control_H3K4me1.contact_map_10K.cool \
        --target_normalization log2 \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 --accumulate_grad_batches 2 \
        --precision 16-mixed \
        --max_epochs 200 --patience 10 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/multi-modal/epifold_config.yaml \
        --output_dir tmp/multi-modal/HCT116_8M_10K/H3K4me1/seq_only \
        --pearson_loss_weight 0 &
sleep 1

wait
echo "All 10 HCT116 8M/10K multi-modal jobs submitted."
```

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
