# Cross Cell Line HiChIP Prediction

This directory contains code to perform cross cell line evaluations (e.g., using a model trained on Cell Line A to predict HiChIP contact maps for Cell Line B by swapping the input ChIP-seq).

## Scripts

### `cross_predict.py`
Uses an `EpiFold` model trained on one cell line (`--model_sample`) to predict on data (ChIP-seq + HiChIP intervals) from another cell line (`--data_sample`).

**Usage:**
```bash
python cross_predict.py --model_sample K562 --data_sample GM12878 --mark H3K27ac --mode seq_chip
```

### Run all combinations
To run cross-predictions across all cell lines for a specific mark (e.g., `H3K27ac`), you can use a bash loop:

```bash
# List of all H3K27ac cell lines from metadata
SAMPLES=("KG1a" "IOMM_Lee" "HCT116" "GM12878" "DLD1" "KATOIII" "HepG2" "K562" "PC3" "Raji" "NCI_N87" "U87_MG" "A549" "PANC1" "SK_OV_3" "CH157" "LNCaP" "MDA_MB_231" "OVCAR3" "5637" "MCF7")
MARK="H3K27me3"

for model in "${SAMPLES[@]}"; do
    for data in "${SAMPLES[@]}"; do
        if [ "$model" != "$data" ]; then
            echo "=========================================================="
            echo "Running Model: $model -> Data: $data"
            echo "=========================================================="
            python manuscript/HiChIP/cross-cell-line/cross_predict.py \
                --model_sample "$model" \
                --data_sample "$data" \
                --mark "$MARK" \
                --mode seq_chip
        fi
    done
done
```