# TCGA Data Processing and Training Workflows

This document records the steps needed to preprocess the TCGA HiChIP data and train the model.

## 1. Data Preprocessing

We use `paper/src/preprocess.py` to process `.cool` files and generate the `intervals.csv` files used for training.

We can run this for all the TCGA `.cool` files using a loop:

```bash
for mcool_file in paper/data/TCGA_HiChIP/mcool/*T1_H3K27ac.allValidPairs.mcool; do
    sample_name=$(basename $mcool_file | sed 's/.allValidPairs.mcool//')
    
    # Optional: split into different cancer types if you know them from sample_name
    output_dir="paper/data/processed/TCGA/${sample_name}"
    
    echo "Processing $sample_name ..."
    python paper/src/preprocess.py \
        --cool_file $mcool_file \
        --resolution 10_000 \
        --span_size 4_000_000 \
        --step_size 1_000_000 \
        --min_intervals 2000 \
        --output_dir $output_dir
done
```

## 2. Model Training

After generating the `intervals.csv` for the cases, we can batch train the models for the TCGA data using `paper/src/train.py`.

Assuming you have prepared your `sample_cnv_map.tsv` containing the mapping (with columns: `sample_stem`, `cool_file`, `cnv_file`, `cancer_type`, `intervals_file`), you can run the following script to submit jobs:

```bash
while IFS=$'\t' read -r sample_stem cool_file cnv_file cancer_type intervals_file; do
    # Skip header
    if [[ "$sample_stem" == "sample_stem" ]]; then
        continue 
    fi

    # Check if intervals exist
    if [ ! -f "$intervals_file" ]; then
        echo "Warning: Intervals file not found for ${sample_stem} ($intervals_file). Skipping..."
        continue
    fi

    echo "Submitting Training Job for: Cancer=${cancer_type} Sample=${sample_stem}"

    srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:2 -c 12 --mem 160G --ntasks-per-node=2 \
        -J TCGA_${cancer_type}_${sample_stem:0:8}_CNV \
        python paper/src/train.py \
        --intervals_file ${intervals_file} \
        --cool_files ${cool_file} \
        --batch_size 4 \
        --target_normalization log2 --use_fold fold0 \
        --learning_rate 0.0003 --patience 30 \
        --max_epochs 200 --rc --max_seq_shift 15 --n_shifts_per_sample 3 \
        --cnv_file ${cnv_file} \
        --model_params tmp/EpiFold/Feb23/model_config_TCGA_H3K27ac_CNV.yaml \
        --output_dir tmp/EpiFold/Feb23/TCGA_${cancer_type}_${sample_stem:0:8}_CNV &

    sleep 2
done < paper/data/TCGA_HiChIP/sample_cnv_map.tsv
```
