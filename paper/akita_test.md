# Compare the performance of Akita

- reference paper: [Predicting 3D genome folding from DNA sequence with Akita](https://www.nature.com/articles/s41592-020-0958-x)
- code repository: [Akita](https://github.com/calico/basenji/tree/master/manuscripts/akita)

## Download the data used in the Akita paper

- two Micro-C datasets from the 4D Nucleome project, two cell lines: HFF and H1hESC
- Akita model
  - resolution: 2048
  - span size: 1048576 (2048 * 512)
- training configurations: <https://github.com/calico/basenji/tree/master/manuscripts/akita/data>

```bash
mkdir -p tmp/akita/data/cool_files
# found data url from https://nbviewer.org/github/gfudenberg/basenji/blob/master/manuscripts/akita/tutorial.ipynb
# https://storage.googleapis.com/basenji_hic/tutorials/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool
# https://storage.googleapis.com/basenji_hic/tutorials/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool
wget -O tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool https://storage.googleapis.com/basenji_hic/tutorials/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool
wget -O tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool https://storage.googleapis.com/basenji_hic/tutorials/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool

```

## Predict using the akita model

```bash
git clone https://github.com/calico/basenji.git tmp/akita/basenji
cd tmp/akita/basenji
conda create -n basenji python=3.9 tensorflow-gpu=2.8 -c default -c conda-forge -c nvidia
conda activate basenji
# update the environment.yml to use python 3.9 and tensorflow-gpu 2.8
# conda env create -f environment.yml
# conda install tensorflow-gpu=2.8
pip install -r requirements.txt
python setup.py develop --no-deps

# Download the model
cd manuscripts/akita
sh get_model.sh
sh get_data.sh

# modify the explore_model.ipynb to load the downloaded model and predict on the two Micro-C datasets
# also generate the train/val/test numpy files for EpiFold training
```

## Prepare the data for our experiments and train our model

Default resolution of these two datasets is 2048, we will use a span size of 1048576 (2048 *512) and a step size of  204800 (2048* 100).

```bash
conda activate epifold
# 1MB long range data preparation, 2048 * 512 = 1,048,576
python paper/src/preprocess.py \
    --cool_file tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --span_size 1_048_576 --step_size 204800 \
    --output_dir tmp/akita/data/HFF_MicroC_1MB_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --span_size 1_048_576 --step_size 204800 \
    --output_dir tmp/akita/data/H1hESC_MicroC_1MB_preprocessed

# 1.5MB long range data preparation, 2048 * 768 = 1,572,864
python paper/src/preprocess.py \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --span_size 1_572_864 --step_size 314572 \
    --output_dir tmp/akita/data/H1hESC_MicroC_1.5MB_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --span_size 1_572_864 --step_size 314572 \
    --output_dir tmp/akita/data/HFF_MicroC_1.5MB_preprocessed

# 2MB long range data preparation, 2048 * 1000 = 20400
python paper/src/preprocess.py \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --span_size 2097152 --step_size 409600 \
    --output_dir tmp/akita/data/H1hESC_MicroC_2MB_preprocessed

python paper/src/preprocess.py \
    --cool_file tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --span_size 2097152 --step_size 409600 \
    --output_dir tmp/akita/data/HFF_MicroC_2MB_preprocessed

# train the model on the 2MB long range data
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/H1hESC_MicroC_2MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/H1hESC_MicroC_2MB_Dec2 \
    --max_epochs 100 \
    --window_size 2_097_152 --devices 0

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/H1hESC_MicroC_2MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/H1hESC_MicroC_2MB_Dec2_h100_dropout0.5_ove \
    --max_epochs 100 \
    --target_normalization ove \
    --window_size 2_097_152 --devices 0 --target_crop_size 32

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/H1hESC_MicroC_2MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/H1hESC_MicroC_2MB_Dec2_a100_dropout0.5 \
    --max_epochs 100 \
    --batch_size 2 \
    --window_size 2_097_152 --devices 0 --target_crop_size 32

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/HFF_MicroC_2MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/HFF_MicroC_2MB_Dec2_a100_dropout0.5 \
    --max_epochs 100 --batch_size 2 \
    --window_size 2_097_152 --devices 0 --target_crop_size 32

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/HFF_MicroC_2MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/HFF_MicroC_2MB_Dec2_h100_dropout0.5 \
    --max_epochs 100 \
    --window_size 2_097_152 --devices 0 --target_crop_size 32

# train the model on the 2MB long range data
python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/H1hESC_MicroC_2MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/H1hESC_MicroC_2MB \
    --max_epochs 30 \
    --window_size 2_097_152 --devices 0,1

python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/HFF_MicroC_1MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/HFF_MicroC_1MB \
    --window_size 1_048_576 --max_epochs 50

python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/sequences.bed \
    --cool_file tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/HFF_MicroC_1MB_30 \
    --learning_rate 0.0002 --target_normalization ove --target_crop_size 16 \
    --window_size 1_048_576 --max_epochs 50 --devices 0,1


# multi-task
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/sequences.bed \
    --batch_size 2 \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool,tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/MicroC_1MB_multitask_Nov21_mcool_input \
    --learning_rate 0.0003 --target_normalization ove --target_crop_size 16 \
    --window_size 1_048_576 --devices 0 --rc --max_seq_shift 16 --max_epochs 150

# use akita processed data numpy files for multi-task training
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 16 --mem 80G \
    python paper/src/train_on_akita_data.py \
    --model_params paper/src/model_config_Akita.yaml \
    --max_epochs 150 --output_dir tmp/akita/EpiFold/MicroC_1MB_multitask_Nov20_E96_Epoch150

# Dec 2 dropout change

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/H1hESC_MicroC_2MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/H1hESC_MicroC_2MB_Dec2_h100_dropout0.5_diagonal2 \
    --max_epochs 100 \
    --window_size 2_097_152 --devices 0 --target_crop_size 32 --diagonal_offset 2


srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/H1hESC_MicroC_2MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --max_epochs 100 \
    --window_size 2_097_152 --devices 0 --target_crop_size 64 --diagonal_offset 2 \
    --output_dir tmp/akita/EpiFold/H1hESC_MicroC_2MB_Dec2_h100_dropout0.5_diagonal2_crop64


srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/data/H1hESC_MicroC_2MB_preprocessed/intervals.csv \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool,tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/MicroC_2MB_multitask_Dec2_h100_dropout0.5_diagonal2 \
    --window_size 2_097_152 --devices 0 --target_crop_size 32 --diagonal_offset 2

# Dec 3
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 80G \
    python paper/src/train_on_akita_data.py \
    --model_params paper/src/model_config_Akita_data.yaml \
    --max_epochs 150 --output_dir tmp/akita/EpiFold/Dec3/akita_data_h100

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/basenji/manuscripts/akita/data/sequences.bed \
    --akita \
    --max_epochs 100 \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/Dec3/Akita_bed \
    --window_size 1_048_576 --devices 0 --target_crop_size 16 --diagonal_offset 2
```
