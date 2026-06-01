# Multi-Scale EpiFold Models for HiChIP Data

This folder contains commands to train and evaluate EpiFold models at different genomic scales and resolutions:
1. **4Mb input length, 5kb resolution (`4M_5k`)**
2. **8Mb input length, 10kb resolution (`8M_10k`)**

We use the exact same cell lines and data sources as the main HiChIP analysis.

---

## 1. 4Mb Input Length, 5kb Resolution (4M_5k)

### Data Preprocessing
Generate genomic intervals at 4 Mb windows, 5 kb resolution:

```bash
conda activate /projects/p32700/conda_envs/epifold

# We run for a single cell line (DLD1) and a single mark (H3K27ac) as an example.
cell_type="DLD1"
mark="H3K27ac"
mcool_path="manuscript/data/hichip/cool/DLD1-H3K27ac_231113.mcool"
output_dir="manuscript/HiChIP/multi_scale_models/data/processed/${cell_type}_HiChIP_${mark}_4Mb_5kb"

python3 manuscript/src/preprocess.py \
    --cool_file "$mcool_path" \
    --resolution 5000 \
    --span_size 4_000_000 \
    --step_size 1000000 \
    --n_jobs -1 \
    --output_dir "$output_dir"
```

### Model Training
Train the `Seq + ChIP` model for DLD1:

```bash
conda activate /projects/p32700/conda_envs/epifold

cell_type="DLD1"
mark="H3K27ac"
mcool_path="manuscript/data/hichip/cool/DLD1-H3K27ac_231113.mcool"
bw_path="manuscript/data/chipseq/bigwig/DLD1-H3K27ac_220204.cpm.bw"
out_base="manuscript/HiChIP/multi_scale_models/tmp/${cell_type}_${mark}_5k_4MB"

# Seq + ChIP
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:1 --constraint="sxm" -c 12 --mem 120G \
    -J "HiChIP_4M_${cell_type}_${mark}_seq_chip" \
    --output "${out_base}_seq_chip.log" \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files "$mcool_path" \
        --target_normalization log2 \
        --bw_files "$bw_path" \
        --window_size 4_000_000 --resolution 5_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 2 \
        --max_epochs 200 --patience 20 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/HiChIP/epifold_config.yaml \
        --output_dir "${out_base}_seq_chip" \
        --pearson_loss_weight 0
```
*(Note: batch size is reduced to 1 here as 4Mb inputs at 5kb resolution require more GPU VRAM. You can test `batch_size 2` if your GPUs have 80GB).*

---

## 2. 8Mb Input Length, 10kb Resolution (8M_10k)

### Data Preprocessing
Generate genomic intervals at 8 Mb windows, 10 kb resolution:

```bash
conda activate /projects/p32700/conda_envs/epifold

# We run for a single cell line (DLD1) and a single mark (H3K27ac) as an example.
cell_type="DLD1"
mark="H3K27ac"
mcool_path="manuscript/data/hichip/cool/DLD1-H3K27ac_231113.mcool"
output_dir="manuscript/HiChIP/multi_scale_models/data/processed/${cell_type}_HiChIP_${mark}_8Mb_10kb"

python3 manuscript/src/preprocess.py \
    --cool_file "$mcool_path" \
    --resolution 10000 \
    --span_size 8_000_000 \
    --step_size 2000000 \
    --n_jobs -1 \
    --output_dir "$output_dir"
```

### Model Training
Train the `Seq + ChIP` model for DLD1:

```bash
conda activate /projects/p32700/conda_envs/epifold

cell_type="DLD1"
mark="H3K27ac"
mcool_path="manuscript/data/hichip/cool/DLD1-H3K27ac_231113.mcool"
bw_path="manuscript/data/chipseq/bigwig/DLD1-H3K27ac_220204.cpm.bw"
out_base="manuscript/HiChIP/multi_scale_models/tmp/${cell_type}_${mark}_10k_8MB"

# Seq + ChIP
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:1 --constraint="sxm" -c 12 --mem 120G \
    -J "HiChIP_8M_${cell_type}_${mark}_seq_chip" \
    --output "${out_base}_seq_chip.log" \
    env PYTHONPATH=src python -m epifold.training.train \
        --cool_files "$mcool_path" \
        --target_normalization log2 \
        --bw_files "$bw_path" \
        --window_size 8_000_000 --resolution 10_000 \
        --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
        --batch_size 1 \
        --accumulate_grad_batches 2 \
        --max_epochs 200 --patience 20 --learning_rate 0.0003 \
        --random_samples_per_epoch 3000 \
        --model_params manuscript/HiChIP/epifold_config.yaml \
        --output_dir "${out_base}_seq_chip" \
        --pearson_loss_weight 0
```
*(Note: 8Mb input at 10kb resolution yields an 800x800 contact matrix, which is same shape as 4Mb at 5kb resolution. `batch_size 1` or `2` should work depending on GPU memory).*
