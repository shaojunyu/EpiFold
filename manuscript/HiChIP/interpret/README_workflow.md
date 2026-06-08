# Whole-Genome Predictions for HiChIP Models

This directory contains scripts to generate whole-genome predictions across all available cell lines using the trained EpiFold models (both `seq_only` and `seq_chip` variants).

## 1. Prerequisites

We have already generated a consensus interval set containing 4,047 high-quality 2Mb regions (step size 500kb) that passed QC across all cell lines. This ensures our predictions are strictly comparable.

## 2. Running Predictions via SLURM

To maximize throughput, we submit each model run as an independent SLURM job to the `gengpu` partition. All output `.npz` files (predictions and targets saved as `float16` to save space) and logs will be written to `/projects/b1042/bme4234/epifold/whole_genome_pred/`.

You can start the batch prediction by copying and pasting the following block into your terminal:

```bash
conda activate /projects/p32700/conda_envs/epifold

# Define directories
WORK_DIR="/projects/b1042/bme4234/epifold/whole_genome_pred"
PRED_DIR="${WORK_DIR}/predictions"
LOG_DIR="${WORK_DIR}/logs"

# Ensure target directories exist
mkdir -p "$PRED_DIR"
mkdir -p "$LOG_DIR"

# Copy the consensus file to the target work directory
cp manuscript/results/HiChIP_interpret/consensus/consensus_whole_genome_2Mb_5kb.csv "$WORK_DIR/"
echo "Consensus intervals copied to $WORK_DIR"
echo "Starting jobs via srun..."

# Loop over all valid runs in tmp/HiChIP
for RUN_DIR in tmp/HiChIP/*; do
    if [ -d "$RUN_DIR" ]; then
        RUN_NAME=$(basename "$RUN_DIR")
        
        # Check if the run has a valid checkpoint
        if ls "$RUN_DIR/lightning_logs/checkpoints/"*.ckpt 1> /dev/null 2>&1; then
            
            echo "Launching srun for $RUN_NAME..."
            
            # Submit a SLURM job for this specific run in the background using srun
            srun -p gengpu -A p32700 -t 12:00:00 --gres gpu:1 -c 8 --mem 60G \
                -J "pred_${RUN_NAME}" \
                --output "${LOG_DIR}/${RUN_NAME}.log" \
                env PYTHONPATH=src python3 manuscript/HiChIP/interpret/2_predict_whole_genome.py --run_name ${RUN_NAME} &
            
            # Add a small delay to prevent overwhelming the SLURM scheduler
            sleep 1
        fi
    fi
done

echo "All jobs dispatched! Waiting for them to complete..."
wait
echo "All predictions finished!"
```

## 3. Downstream Analysis

Once all jobs have completed, the `.npz` matrices in `/projects/b1042/bme4234/epifold/whole_genome_pred/predictions/` can be used to extract the 500kb core centers, compute $\Delta\text{SCC}$, and identify "Epigenetic-driven" vs "Sequence-driven" structural hubs.

## 3. Parallel SCC Calculation

After the whole-genome predictions are generated, you can calculate the SCC and Delta SCC (both globally and for the center 1Mb) for each sample/mark combination in parallel. The script `3_compute_delta_scc.py` takes a specific sample and mark and processes them using 16 cores. 

We submit these calculations as individual jobs to the `gengpu` or compute partition. The results will be saved as separate CSV files under `/projects/b1042/bme4234/epifold/whole_genome_pred/analysis/`.

You can start the batch SCC calculation by copying and pasting the following block into your terminal:

```bash
# Define directories
WORK_DIR="/projects/b1042/bme4234/epifold/whole_genome_pred"
PRED_DIR="${WORK_DIR}/predictions"
LOG_DIR="${WORK_DIR}/logs"
ANALYSIS_DIR="${WORK_DIR}/analysis"

# Ensure target directories exist
mkdir -p "$ANALYSIS_DIR"
mkdir -p "$LOG_DIR"

echo "Submitting SCC calculation jobs via srun..."

# Loop over all seq_chip prediction files to find unique sample/mark combinations
for FILE in "${PRED_DIR}"/*_seq_chip.npz; do
    if [ -f "$FILE" ]; then
        FILENAME=$(basename "$FILE")
        
        # Remove suffix to get "Sample_Mark_5k_2MB"
        BASE_NAME=${FILENAME%_5k_2MB_seq_chip.npz}
        
        # Extract sample and mark (Mark is the last part after the last underscore)
        MARK=${BASE_NAME##*_}
        SAMPLE=${BASE_NAME%_${MARK}}
        
        ONLY_FILE="${PRED_DIR}/${SAMPLE}_${MARK}_5k_2MB_seq_only.npz"
        
        # Check if matching seq_only file exists
        if [ -f "$ONLY_FILE" ]; then
            echo "Launching SCC calculation for ${SAMPLE} ${MARK}..."
            
            # Submit a SLURM job for this specific sample and mark
            # Using 16 CPUs and 64G memory for fast parallel processing
            srun -p genomics -A b1042 -t 02:00:00 -c 16 --mem 64G \
                -J "scc_${SAMPLE}_${MARK}" \
                --output "${LOG_DIR}/scc_${SAMPLE}_${MARK}.log" \
                env PYTHONPATH=src python3 manuscript/HiChIP/interpret/3_compute_delta_scc.py --sample "${SAMPLE}" --mark "${MARK}" &
            
            # Add a small delay to prevent overwhelming the SLURM scheduler
            sleep 1
        fi
    fi
done

echo "All SCC calculation jobs dispatched! Waiting for them to complete..."
wait
echo "All SCC calculations finished!"
```
