# Pipeline for the paper

## Step 1 - generate training data
In this step, we generate a dataframe containing all the genomic intervals that we will use to train and test the model. This dataframe will contain the following columns: chrom, start, end; This main objective of this step is to generate valid genomic intervals that have sufficient HiC contact information.

```bash
python src/preprocess.py \
    --mcool_file data/DLD1/DLD1_230801.mcool \
    --resolution 5000 \
    --balance False \
    --genome hg38 \
    --span_size 4_000_000 \
    --step_size 100_000 \
    --diag_zero_rate 0.1 \
    --output_dir data/precessed/DLD1

head -n 5 data/precessed/DLD1/intervals.csv
# chrom,start,end,diag_zero_rate
# chr1,500000,4500000,0.08625
# chr1,600000,4600000,0.06375
# chr1,700000,4700000,0.04125
# chr1,800000,4800000,0.025
```

## Step 2 - train the model
In this step, we train the model using the training data generated in the previous step.
```bash
python src/train.py \
    --intervals_file data/precessed/DLD1/intervals.csv \
    --mcool_file data/DLD1/DLD1_230801.mcool \
    --resolution 5000 \
    --balance False \
    --genome hg38 \
    --span_size 4_000_000 \
    --step_size 100_000 \
    --intervals_file data/precessed/DLD1/intervals.csv \
    --output_dir experiments/DLD1
```