# Pipeline for the paper

## Step 1 - generate training data

In this step, we generate a dataframe containing all the genomic intervals that we will use to train and test the model. This dataframe will contain the following columns: chrom, start, end; This main objective of this step is to generate valid genomic intervals that have sufficient HiC contact information.

```bash
# H3K27ac data preparation
python paper/src/preprocess.py --mcool_file paper/data/hichip/cool/DLD1-H3K27ac_231113.mcool --output_dir paper/data/processed/DLD1_HiChIP_H3K27ac --step_size 500_000
python paper/src/preprocess.py --mcool_file paper/data/hichip/cool/DLD1-H3K27ac_231113.mcool --resolution 5000 --span_size 2_000_000 --step_size 500_000 --output_dir paper/data/processed/DLD1_HiChIP_H3K27ac_2MB

# H3K27me3 data preparation
python paper/src/preprocess.py --mcool_file paper/data/hichip/cool/DLD1-H3K27me3_231108.mcool --output_dir paper/data/processed/DLD1_HiChIP_H3K27me3 --step_size 5_000_00

head -n 5 paper/data/processed/DLD1_HiChIP_H3K27ac/intervals.csv
# chrom,start,end,diag_zero_rate
# chr1,500000,4500000,0.0925
# chr1,1000000,5000000,0.025
# chr1,1500000,5500000,0.025
# chr1,2000000,6000000,0.0225
```

## Step 2 - train the model

In this step, we train the model using the training data generated in the previous step.

```bash
# H3K27ac model
python paper/src/train.py \
    --model_params paper/src/model_config.yaml \
    --intervals_file paper/data/processed/DLD1_HiChIP_H3K27ac/intervals.csv \
    --mcool_file paper/data/hichip/cool/DLD1-H3K27ac_231113.mcool \
    --bw_files paper/data/chipseq/bigwig/DLD1-H3K27ac_220204.cpm.bw \
    --output_dir tmp/experiment/DLD1_Seq_H3K27ac

python paper/src/train.py \
    --model_params paper/src/model_config.yaml \
    --intervals_file paper/data/processed/DLD1_HiChIP_H3K27ac_2MB/intervals.csv \
    --mcool_file paper/data/hichip/cool/DLD1-H3K27ac_231113.mcool \
    --bw_files paper/data/chipseq/bigwig/DLD1-H3K27ac_220204.cpm.bw \
    --window_size 2_000_000 --max_epochs 50 --devices 0,1 \
    --output_dir tmp/experiment/DLD1_Seq_H3K27ac_2MB

# H3K27me3 model
python paper/src/train.py \
    --model_params paper/src/model_config.yaml \
    --intervals_file paper/data/processed/DLD1_HiChIP_H3K27me3_2MB/intervals.csv \
    --mcool_file paper/data/hichip/cool/DLD1-H3K27me3_231108.mcool \
    --bw_files paper/data/chipseq/bigwig/DLD1-H3K27me3_220204.cpm.bw \
    --output_dir tmp/experiment/DLD1_Seq_H3K27me3_2MB \
    --window_size 2_000_000 --max_epochs 30 --debug --devices 0,1
```
