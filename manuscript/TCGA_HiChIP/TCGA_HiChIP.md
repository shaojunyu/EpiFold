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

## Model Training

```bash
# Train models for BRCA samples with matching CNV data
# Only samples with mcool file > 500M
# Uses the hic_cnv_mapping.tsv file that maps HiC files to CNV files

MAPPING_FILE="paper/data/TCGA_HiChIP/hic_cnv_mapping.tsv"
OUTPUT_BASE="tmp/EpiFold/TCGA/Mar8"
MODEL_CONFIG="tmp/EpiFold/TCGA/model_config_TCGA.yaml"
MIN_FILE_SIZE=$((500 * 1024 * 1024))  # 500MB in bytes

# Read the mapping file and process each sample
tail -n +2 "$MAPPING_FILE" | while IFS=$'\t' read -r hic_file cnv_file; do
    # Skip if CNV file is empty (no matching CNV data)
    if [[ -z "$cnv_file" ]]; then
        echo "Skipping $hic_file - no matching CNV file"
        continue
    fi
    
    # Extract sample name from hic file (remove .allValidPairs.hic suffix)
    sample_name="${hic_file%.allValidPairs.hic}"
    
    # Extract cancer type from sample name (e.g., BRCA from BRCA-xxx)
    cancer_type="${sample_name%%-*}"
    
    # Only process BRCA samples
    if [[ "$cancer_type" != "BRCA" ]]; then
        continue
    fi
    
    # Construct paths
    intervals_file="paper/data/processed/TCGA/${sample_name}/intervals.csv"
    mcool_file="paper/data/TCGA_HiChIP/mcool/${sample_name}.allValidPairs.mcool"
    cnv_path="paper/data/TCGA_HiChIP/WGS_ASCAT_CNV_calls/${cnv_file}"
    output_dir="${OUTPUT_BASE}/${sample_name}"
    
    # Check if mcool file exists and is > 500M
    if [[ ! -f "$mcool_file" ]]; then
        echo "Skipping $sample_name - mcool file not found: $mcool_file"
        continue
    fi
    
    file_size=$(stat -c %s "$mcool_file" 2>/dev/null || stat -f %z "$mcool_file" 2>/dev/null)
    if [[ "$file_size" -lt "$MIN_FILE_SIZE" ]]; then
        echo "Skipping $sample_name - mcool file too small: $(( file_size / 1024 / 1024 ))M < 500M"
        continue
    fi
    
    # Check if intervals file exists
    if [[ ! -f "$intervals_file" ]]; then
        echo "Skipping $sample_name - intervals file not found: $intervals_file"
        continue
    fi
    
    echo "Training model for: ${cancer_type} - ${sample_name} (mcool: $(( file_size / 1024 / 1024 ))M)"
    
    # Submit training job WITHOUT CNV
    srun -p gengpu  -A p32700 -t 2-00:00:00 --gres gpu:2 -c 12 --mem 160G --ntasks-per-node=2 \
        -J "TCGA_${cancer_type}_${sample_name:0:15}_noCNV" \
        python paper/src/train.py \
            --intervals_file "$intervals_file" \
            --cool_files "$mcool_file" \
            --window_size 4_000_000 --resolution 10_000 \
            --batch_size 2 \
            --target_normalization log2 --use_fold fold0 \
            --learning_rate 0.0003 --patience 30 \
            --max_epochs 200 --rc --max_seq_shift 15 --n_shifts_per_sample 2 \
            --model_params "$MODEL_CONFIG" \
            --output_dir "${output_dir}_noCNV" &
    
    sleep 2
    
    # Submit training job WITH CNV
    srun -p gengpu  -A p32700 -t 2-00:00:00 --gres gpu:2 -c 12 --mem 160G --ntasks-per-node=2 \
        -J "TCGA_${cancer_type}_${sample_name:0:15}_CNV" \
        python paper/src/train.py \
            --intervals_file "$intervals_file" \
            --cool_files "$mcool_file" \
            --window_size 4_000_000 --resolution 10_000 \
            --batch_size 2 \
            --target_normalization log2 --use_fold fold0 \
            --learning_rate 0.0003 --patience 30 \
            --max_epochs 200 --rc --max_seq_shift 15 --n_shifts_per_sample 2 \
            --cnv_file "$cnv_path" \
            --model_params "$MODEL_CONFIG" \
            --output_dir "${output_dir}_CNV" &
    
    # Add a small delay between job submissions
    sleep 2
done

echo "All training jobs submitted!"
```
