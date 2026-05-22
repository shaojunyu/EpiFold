# Application of EpiFold model to HiChIP data

This task applies EpiFold to HiChIP data across 21 cell lines with two histone modifications (H3K27ac and H3K27me3), using matching ChIP-seq tracks as auxiliary input (Seq + ChIP) alongside a sequence-only baseline (Seq only).

## Data

| Cell Type    | H3K27ac | H3K27me3 |
|--------------|---------|----------|
| 5637         | ✓       | ✓        |
| A549         | ✓       | ✓        |
| CH157        | ✓       | ✓        |
| DLD1         | ✓       | ✓        |
| GM12878      | ✓       | ✓        |
| HCT116       | ✓       | ✓        |
| HepG2        | ✓       | ✓        |
| IOMM_Lee     | ✓       | ✓        |
| K562         | ✓       | ✓        |
| KATOIII      | ✓       | ✓        |
| KG1a         | ✓       | ✓        |
| LNCaP        | ✓       | ✓        |
| MCF7         | ✓       | ✓        |
| MDA_MB_231   | ✓       | ✓        |
| NCI_N87      | ✓       | ✓        |
| OVCAR3       | ✓       | ✓        |
| PANC1        | ✓       | ✓        |
| PC3          | ✓       | ✓        |
| Raji         | ✓       | ✓        |
| SK_OV_3      | ✓       | ✓        |
| U87_MG       | ✓       | ✓        |

Complete file paths are listed in `HiChIP_data_metadata.csv`.

- `.mcool` files: HiChIP contact matrices in `manuscript/data/hichip/cool/`
- `.bw` files: matching ChIP-seq signal tracks in `manuscript/data/chipseq/bigwig/`

## Data Preprocessing

Generate genomic intervals for training/evaluation at 2 Mb windows, 5 kb resolution:

```bash
conda activate /projects/p32700/conda_envs/epifold

tail -n +2 manuscript/HiChIP/HiChIP_data_metadata.csv | while IFS=',' read -r cell_type mark mcool bw; do
    mcool_path="manuscript/${mcool#./}"
    output_dir="manuscript/data/processed/${cell_type}_HiChIP_${mark}_2Mb_5kb"

    python3 manuscript/src/preprocess.py \
        --cool_file "$mcool_path" \
        --resolution 5000 --span_size 2_000_000 --step_size 500000 \
        --n_jobs -1 \
        --output_dir "$output_dir"
done
```

Optional filters (same style as other tasks) can be enabled when needed:

```bash
python3 manuscript/src/preprocess.py \
    --cool_file manuscript/data/hichip/cool/DLD1-H3K27ac_231113.mcool \
    --resolution 5000 --span_size 2_000_000 --step_size 500_000 \
    --diag_NA_rate 0.01 \
    --min_intervals 2000 \
    --n_jobs -1 \
    --output_dir manuscript/data/processed/DLD1_HiChIP_H3K27ac_2Mb_5kb
```

## Model Training

Train two models per sample: Seq + ChIP (with matching ChIP-seq bigwig) and Seq only (without). All jobs are submitted to SLURM in parallel.

```bash
conda activate /projects/p32700/conda_envs/epifold

tail -n +2 manuscript/HiChIP/HiChIP_data_metadata.csv | while IFS=',' read -r cell_type mark mcool bw; do
    mcool_path="manuscript/${mcool#./}"
    bw_path="manuscript/${bw#./}"
    out_base="tmp/HiChIP/${cell_type}_${mark}_5k_2MB"

    # Seq + ChIP
    srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:1 -c 12 --mem 80G \
        -J "HiChIP_${cell_type}_${mark}_seq_chip" \
        --output "${out_base}_seq_chip.log" \
        env PYTHONPATH=src python -m epifold.training.train \
            --cool_files "$mcool_path" \
            --target_normalization log2 \
            --bw_files "$bw_path" \
            --window_size 2_000_000 --resolution 5_000 \
            --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
            --batch_size 2 \
            --max_epochs 200 --patience 20 --learning_rate 0.0003 \
            --random_samples_per_epoch 3000 \
            --model_params manuscript/HiChIP/epifold_config.yaml \
            --output_dir "${out_base}_seq_chip" \
            --pearson_loss_weight 0 &
    sleep 1

    # Seq only
    srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:1 -c 12 --mem 80G \
        -J "HiChIP_${cell_type}_${mark}_seq_only" \
        --output "${out_base}_seq_only.log" \
        env PYTHONPATH=src python -m epifold.training.train \
            --cool_files "$mcool_path" \
            --target_normalization log2 \
            --window_size 2_000_000 --resolution 5_000 \
            --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
            --batch_size 2 \
            --max_epochs 200 --patience 20 --learning_rate 0.0003 \
            --random_samples_per_epoch 3000 \
            --model_params manuscript/HiChIP/epifold_config.yaml \
            --output_dir "${out_base}_seq_only" \
            --pearson_loss_weight 0 &
    sleep 1
done
wait
```

### Example — DLD1, H3K27ac (single sample)

```bash
# conda activate /projects/p32700/conda_envs/epifold
# PYTHONPATH=src python -m epifold.training.train \
#     --cool_files manuscript/data/hichip/cool/DLD1-H3K27ac_231113.mcool \
#     --target_normalization log2 \
#     --bw_files manuscript/data/chipseq/bigwig/DLD1-H3K27ac_220204.cpm.bw \
#     --window_size 2_000_000 --resolution 5_000 \
#     --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
#     --batch_size 2 \
#     --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#     --random_samples_per_epoch 3000 \
#     --model_params manuscript/HiChIP/epifold_config.yaml \
#     --output_dir tmp/HiChIP/DLD1_H3K27ac_5k_2MB_seq_chip \
#     --pearson_loss_weight 0
#
# PYTHONPATH=src python -m epifold.training.train \
#     --cool_files manuscript/data/hichip/cool/DLD1-H3K27ac_231113.mcool \
#     --target_normalization log2 \
#     --window_size 2_000_000 --resolution 5_000 \
#     --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
#     --batch_size 2 \
#     --max_epochs 200 --patience 20 --learning_rate 0.0003 \
#     --random_samples_per_epoch 3000 \
#     --model_params manuscript/HiChIP/epifold_config.yaml \
#     --output_dir tmp/HiChIP/DLD1_H3K27ac_5k_2MB_seq_only \
#     --pearson_loss_weight 0
```

## Command-Only Workflow (Cell Line HiChIP)

### Genomic Regions Generation (batch)

Use `manuscript/src/preprocess.py` directly from metadata:

```bash
conda activate /projects/p32700/conda_envs/epifold

tail -n +2 manuscript/HiChIP/HiChIP_data_metadata.csv | while IFS=',' read -r cell_type mark mcool bw; do
    mcool_path="manuscript/${mcool#./}"
    output_dir="manuscript/data/processed/${cell_type}_HiChIP_${mark}_2Mb_5kb"

    python3 manuscript/src/preprocess.py \
        --cool_file "$mcool_path" \
        --resolution 5000 \
        --span_size 2_000_000 \
        --step_size 500_000 \
        --n_jobs -1 \
        --output_dir "$output_dir"
done
```

Optional strict filtering:

```bash
python3 manuscript/src/preprocess.py \
    --cool_file manuscript/data/hichip/cool/DLD1-H3K27ac_231113.mcool \
    --resolution 5000 \
    --span_size 2_000_000 \
    --step_size 500_000 \
    --diag_NA_rate 0.01 \
    --min_intervals 2000 \
    --n_jobs -1 \
    --output_dir manuscript/data/processed/DLD1_HiChIP_H3K27ac_2Mb_5kb
```

### Performance Summary

`manuscript/HiChIP/performance_summary.ipynb` scans `tmp/HiChIP/*` and summarizes Seq + ChIP vs Seq only performance to `manuscript/results/HiChIP_summary/`.
