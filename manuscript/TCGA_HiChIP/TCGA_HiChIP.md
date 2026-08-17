## CNV-related data

ref: Three-dimensional genome landscape of primary human cancers <https://www.nature.com/articles/s41588-025-02188-0>

- data: <https://gdc.cancer.gov/about-data/publications/TCGA-HiChIP-2024>

```bash
mkdir -p data/TCGA_HiChIP
cd data/TCGA_HiChIP

# download the CNV calls
wget "https://api.gdc.cancer.gov/data/aad08a42-b9c6-4c94-a24d-a1271b096e31" -O "WGS_ASCAT_CNV_calls.tar.gz"
# download the metadata
wget "https://api.gdc.cancer.gov/data/2188fa64-dc1f-4609-9ec8-c249b1121861" -O "TCGA_HiChIP_metadata.tsv"
# download the HiChIP data
wget -O "TCGA_HiChIP_hic.tar.gz" https://api.gdc.cancer.gov/data/c50c94a0-5d41-4181-a097-6ffc7a6ce48b
tar -xzf TCGA_HiChIP_hic.tar.gz

# convert .hic to .cool
mkdir -p cool
for file in TCGA_HiChIP_hic/*.hic; do
    base=$(basename "$file" .hic)
    echo "Converting $file to cool/${base}_5kb.cool"
    srun -p genomicsguest -A b1042 -t 2-00:00:00 -c 2 --mem 10G \
        hic2cool convert -r 5000 -p 1 "$file" "cool/${base}_5kb.cool" &
    # get return code of the last command, if it's not 0, print an error message and exit
    # if [ $? -ne 0 ]; then
    #     echo "Error converting $file to cool format. Exiting."
    #     exit 1
    # fi
done


for file in TCGA_HiChIP_hic/*.hic; do
    base=$(basename "$file" .hic)
    echo "Converting $file to mcool/${base}.mcool"
    srun -p genomicsguest -A b1042 -t 2-00:00:00 -c 2 --mem 10G \
        hic2cool convert -p 1 "$file" "mcool/${base}.mcool" &
    # get return code of the last command, if it's not 0, print an error message and exit
    # if [ $? -ne 0 ]; then
    #     echo "Error converting $file to cool format. Exiting."
    #     exit 1
    # fi
done

```

## Data Preprocessing

```bash
for mcool_file in manuscript/data/TCGA_HiChIP/mcool/*T1_H3K27ac.allValidPairs.mcool; do
    sample_name=$(basename $mcool_file | sed 's/.allValidPairs.mcool//')
    
    # Optional: split into different cancer types if you know them from sample_name
    output_dir="manuscript/data/processed/TCGA/${sample_name}_10M"
    
    echo "Processing $sample_name ..."
    python manuscript/src/preprocess.py \
        --cool_file $mcool_file \
        --resolution 10_000 \
        --span_size 10_000_000 \
        --step_size 2_000_000 \
        --min_intervals 2000 \
        --output_dir $output_dir
done
```

## Model Training: Seq only vs Seq + CNV (v3)

Each BRCA sample is trained independently with two otherwise identical models:

- `seq_only`: DNA sequence only.
- `seq_cnv`: DNA sequence plus the matched ASCAT total-copy-number track.

Both models predict the same 4 Mb H3K27ac HiChIP target at 10 kb resolution
(400 x 400 bins). CNV values use the default stable transform
`log2(Copy_Number / 2 + 1)`. The only input difference between each paired run
is the presence of `--cnv_file`.

The v3 architecture uses an 11-block encoder (15,356 bp receptive field), no
encoder skip connections, legacy `flatten + Linear` chunk projection,
`concat` pair features with output symmetrization, and a 7-block decoder
(257-bin receptive field). See
`manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml`.

5 BRCA samples with mcool > 500M and matching CNV data:

| Sample | mcool size | CNV file |
|--------|-----------|----------|
| BRCA-8D1E6006-85CB-484A-8B5C-30766D90137B-X005-S02-B1-T1_H3K27ac | 521M | 278a53ec-162d-45bf-a3b6-bb259ac1f1a8.wgs.ASCAT.copy_number_variation.seg.txt |
| BRCA-94AF19F0-1F2A-41EC-8CB6-96C76227811F-X003-S01-B1-T1_H3K27ac | 772M | a1cd3939-84bf-4f36-acc1-75347ed8bff6.wgs.ASCAT.copy_number_variation.seg.txt |
| BRCA-C147AAD5-A8F1-41D5-8709-21820BE50902-X005-S01-B1-T1_H3K27ac | 514M | a7c26dde-f8c4-4534-9c04-a90203311791.wgs.ASCAT.copy_number_variation.seg.txt |
| BRCA-C9C8D426-A3FD-4455-89A9-768BC01D66A9-X003-S02-B1-T1_H3K27ac | 565M | 6b20f4a5-91c3-482f-a923-6be878ec942f.wgs.ASCAT.copy_number_variation.seg.txt |
| BRCA-DD69EDE9-142D-46E2-AA06-58D07D3230FB-X002-S04-B1-T1_H3K27ac | 632M | 0af39534-c671-4121-8ca6-dbdb27ec78a5.wgs.ASCAT.copy_number_variation.seg.txt |

The following 10 commands are standalone and can be launched one at a time.

```bash
# BRCA-8D1E6006: Seq only
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-8D1E6006/seq_only
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-8D1E6006_seq \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-8D1E6006/seq_only.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-8D1E6006-85CB-484A-8B5C-30766D90137B-X005-S02-B1-T1_H3K27ac.allValidPairs.mcool \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-8D1E6006/seq_only

# BRCA-8D1E6006: Seq + CNV
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-8D1E6006/seq_cnv
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-8D1E6006_cnv \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-8D1E6006/seq_cnv.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-8D1E6006-85CB-484A-8B5C-30766D90137B-X005-S02-B1-T1_H3K27ac.allValidPairs.mcool \
    --cnv_file manuscript/data/TCGA_HiChIP/WGS_ASCAT_CNV_calls/278a53ec-162d-45bf-a3b6-bb259ac1f1a8.wgs.ASCAT.copy_number_variation.seg.txt \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-8D1E6006/seq_cnv

# BRCA-94AF19F0: Seq only
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-94AF19F0/seq_only
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-94AF19F0_seq \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-94AF19F0/seq_only.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-94AF19F0-1F2A-41EC-8CB6-96C76227811F-X003-S01-B1-T1_H3K27ac.allValidPairs.mcool \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-94AF19F0/seq_only

# BRCA-94AF19F0: Seq + CNV
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-94AF19F0/seq_cnv
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-94AF19F0_cnv \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-94AF19F0/seq_cnv.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-94AF19F0-1F2A-41EC-8CB6-96C76227811F-X003-S01-B1-T1_H3K27ac.allValidPairs.mcool \
    --cnv_file manuscript/data/TCGA_HiChIP/WGS_ASCAT_CNV_calls/a1cd3939-84bf-4f36-acc1-75347ed8bff6.wgs.ASCAT.copy_number_variation.seg.txt \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-94AF19F0/seq_cnv

# BRCA-C147AAD5: Seq only
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C147AAD5/seq_only
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-C147AAD5_seq \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C147AAD5/seq_only.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-C147AAD5-A8F1-41D5-8709-21820BE50902-X005-S01-B1-T1_H3K27ac.allValidPairs.mcool \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C147AAD5/seq_only

# BRCA-C147AAD5: Seq + CNV
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C147AAD5/seq_cnv
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-C147AAD5_cnv \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C147AAD5/seq_cnv.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-C147AAD5-A8F1-41D5-8709-21820BE50902-X005-S01-B1-T1_H3K27ac.allValidPairs.mcool \
    --cnv_file manuscript/data/TCGA_HiChIP/WGS_ASCAT_CNV_calls/a7c26dde-f8c4-4534-9c04-a90203311791.wgs.ASCAT.copy_number_variation.seg.txt \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C147AAD5/seq_cnv

# BRCA-C9C8D426: Seq only
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C9C8D426/seq_only
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-C9C8D426_seq \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C9C8D426/seq_only.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-C9C8D426-A3FD-4455-89A9-768BC01D66A9-X003-S02-B1-T1_H3K27ac.allValidPairs.mcool \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C9C8D426/seq_only

# BRCA-C9C8D426: Seq + CNV
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C9C8D426/seq_cnv
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-C9C8D426_cnv \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C9C8D426/seq_cnv.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-C9C8D426-A3FD-4455-89A9-768BC01D66A9-X003-S02-B1-T1_H3K27ac.allValidPairs.mcool \
    --cnv_file manuscript/data/TCGA_HiChIP/WGS_ASCAT_CNV_calls/6b20f4a5-91c3-482f-a923-6be878ec942f.wgs.ASCAT.copy_number_variation.seg.txt \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-C9C8D426/seq_cnv

# BRCA-DD69EDE9: Seq only
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-DD69EDE9/seq_only
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-DD69EDE9_seq \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-DD69EDE9/seq_only.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-DD69EDE9-142D-46E2-AA06-58D07D3230FB-X002-S04-B1-T1_H3K27ac.allValidPairs.mcool \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-DD69EDE9/seq_only

# BRCA-DD69EDE9: Seq + CNV
mkdir -p tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-DD69EDE9/seq_cnv
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 12 --mem 80G \
    -J BRCA-DD69EDE9_cnv \
    --output tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-DD69EDE9/seq_cnv.log \
    env PYTHONPATH=src /gpfs/projects/p32700/conda_envs/epifold/bin/python \
    -m epifold.training.train \
    --cool_files manuscript/data/TCGA_HiChIP/mcool/BRCA-DD69EDE9-142D-46E2-AA06-58D07D3230FB-X002-S04-B1-T1_H3K27ac.allValidPairs.mcool \
    --cnv_file manuscript/data/TCGA_HiChIP/WGS_ASCAT_CNV_calls/0af39534-c671-4121-8ca6-dbdb27ec78a5.wgs.ASCAT.copy_number_variation.seg.txt \
    --window_size 4_000_000 --resolution 10_000 \
    --target_normalization log2 --use_fold fold0 \
    --random_samples_per_epoch 3000 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --batch_size 2 --num_workers 6 --devices 0 --precision bf16-mixed \
    --compile \
    --max_epochs 200 --patience 30 --learning_rate 0.0003 \
    --model_params manuscript/TCGA_HiChIP/epifold_config_v3_4m_10k.yaml \
    --output_dir tmp/TCGA_HiChIP/models/v3_4M_10K/BRCA-DD69EDE9/seq_cnv
```

## Interval Generation for Evaluation

为固定验证集生成 `intervals.csv`，输出到 `manuscript/TCGA_HiChIP/intervals/`。

```bash
source activate /projects/p32700/conda_envs/epifold

MCOOL_DIR="manuscript/data/TCGA_HiChIP/mcool"
INTERVALS_OUT="manuscript/TCGA_HiChIP/intervals"

declare -A SAMPLES
SAMPLES["BRCA-8D1E6006"]="BRCA-8D1E6006-85CB-484A-8B5C-30766D90137B-X005-S02-B1-T1_H3K27ac"
SAMPLES["BRCA-94AF19F0"]="BRCA-94AF19F0-1F2A-41EC-8CB6-96C76227811F-X003-S01-B1-T1_H3K27ac"
SAMPLES["BRCA-C147AAD5"]="BRCA-C147AAD5-A8F1-41D5-8709-21820BE50902-X005-S01-B1-T1_H3K27ac"
SAMPLES["BRCA-C9C8D426"]="BRCA-C9C8D426-A3FD-4455-89A9-768BC01D66A9-X003-S02-B1-T1_H3K27ac"
SAMPLES["BRCA-DD69EDE9"]="BRCA-DD69EDE9-142D-46E2-AA06-58D07D3230FB-X002-S04-B1-T1_H3K27ac"

for short_id in "${!SAMPLES[@]}"; do
    full_name="${SAMPLES[$short_id]}"
    mcool_file="${MCOOL_DIR}/${full_name}.allValidPairs.mcool"
    output_dir="${INTERVALS_OUT}/${short_id}_10M"

    echo "Generating intervals for: ${short_id}"
    PYTHONPATH=src python manuscript/src/preprocess.py \
        --cool_file "$mcool_file" \
        --resolution 10_000 \
        --span_size 10_000_000 \
        --step_size 1_000_000 \
        --min_intervals 200 \
        --diag_NA_rate 0.01 \
        --output_dir "$output_dir"
    echo "Done: ${output_dir}/intervals.csv"
done

echo "All intervals generated!"
```
