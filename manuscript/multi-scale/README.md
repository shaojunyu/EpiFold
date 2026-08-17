# Multi-scale chromatin contact prediction

This workflow trains EpiFold on HFFc6 Micro-C at four genomic spans while
keeping the target resolution fixed at 10 kb. The models predict the complete
contact map at each scale: 200, 400, 800, and 1,000 bins for 2, 4, 8, and
10 Mb, respectively.

## Model design

The four models share the sequence/epigenomic encoder and transformer, but use
a decoder whose receptive field covers the corresponding output axis.

| Model | Output | Encoder RF | Decoder blocks | Decoder RF |
|---|---:|---:|---:|---:|
| 2 Mb | 200 x 200 | 15,356 bp | 7 | 257 bins |
| 4 Mb | 400 x 400 | 15,356 bp | 8 | 513 bins |
| 8 Mb | 800 x 800 | 15,356 bp | 9 | 1,025 bins |
| 10 Mb | 1,000 x 1,000 | 15,356 bp | 9 | 1,025 bins |

All models use 10-kb chunks with 200-bp context on each side. The encoder RF
therefore covers the complete 10,400-bp encoder input. The architecture also
uses symmetric mean/absolute-difference pair features, a learned relative-
distance embedding, and encoder skip connections selected from blocks 6, 8,
and 10. These choices follow the architecture ablations in the Akita, Orca,
and C.Origami benchmarks.

Targets are raw Micro-C counts transformed as `log2(count + 1)`. The loss is
pure MSE; no Pearson-loss term is used. All runs use chr10 for validation and
chr11/chr12 for the held-out test set.

## Training

Run commands from the repository root. The output directories deliberately use
short final-model names under the dedicated `v2` directory and do not overwrite
the earlier exploratory runs in `tmp/multi-scale/HFFc6_*`. The corresponding
new evaluation outputs go to `manuscript/multi-scale/results/v2/`, leaving all
existing figures and arrays untouched.

### 2-Mb model

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres=gpu:h100:1 -c 16 --mem=120G \
  -J epifold_ms_2m \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/HFFc6/HFFc6_MicroC_4DNEX5F27GL2.mcool \
    --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
    --target_normalization log2 \
    --window_size 2000000 --resolution 10000 \
    --val_chroms chr10 --test_chroms chr11,chr12 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --random_samples_per_epoch 3000 \
    --max_epochs 200 --patience 10 --learning_rate 0.0003 \
    --batch_size 4 --num_workers 10 \
    --devices 0 --precision bf16-mixed --seed 42 \
    --model_params manuscript/multi-scale/epifold_config_2m.yaml \
    --output_dir tmp/multi-scale/models/v2/epifold_hffc6_2m
```

### 4-Mb model

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres=gpu:h100:1 -c 16 --mem=120G \
  -J epifold_ms_4m \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/HFFc6/HFFc6_MicroC_4DNEX5F27GL2.mcool \
    --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
    --target_normalization log2 \
    --window_size 4000000 --resolution 10000 \
    --val_chroms chr10 --test_chroms chr11,chr12 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --random_samples_per_epoch 3000 \
    --max_epochs 200 --patience 10 --learning_rate 0.0003 \
    --batch_size 2 --num_workers 10 \
    --devices 0 --precision bf16-mixed --seed 42 \
    --model_params manuscript/multi-scale/epifold_config_4m.yaml \
    --output_dir tmp/multi-scale/models/v2/epifold_hffc6_4m
```

### 8-Mb model

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres=gpu:h100:1 -c 16 --mem=120G \
  -J epifold_ms_8m \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/HFFc6/HFFc6_MicroC_4DNEX5F27GL2.mcool \
    --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
    --target_normalization log2 \
    --window_size 8000000 --resolution 10000 \
    --val_chroms chr10 --test_chroms chr11,chr12 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --random_samples_per_epoch 3000 \
    --max_epochs 200 --patience 10 --learning_rate 0.0003 \
    --batch_size 1 --accumulate_grad_batches 2 --num_workers 10 \
    --devices 0 --precision bf16-mixed --seed 42 \
    --model_params manuscript/multi-scale/epifold_config_8m.yaml \
    --output_dir tmp/multi-scale/models/v2/epifold_hffc6_8m
```

### 10-Mb model

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres=gpu:h100:1 -c 16 --mem=120G \
  -J epifold_ms_10m \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/HFFc6/HFFc6_MicroC_4DNEX5F27GL2.mcool \
    --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
    --target_normalization log2 \
    --window_size 10000000 --resolution 10000 \
    --val_chroms chr10 --test_chroms chr11,chr12 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --random_samples_per_epoch 3000 \
    --max_epochs 200 --patience 10 --learning_rate 0.0003 \
    --batch_size 1 --accumulate_grad_batches 2 --num_workers 10 \
    --devices 0,1 --precision bf16-mixed --seed 42 \
    --model_params manuscript/multi-scale/epifold_config_10m.yaml \
    --output_dir tmp/multi-scale/models/v2/epifold_hffc6_10m
```

If a model does not fit in memory, first reduce only the per-device batch size
and increase `--accumulate_grad_batches` to preserve an effective batch size of
two. Do not reduce decoder depth, because that changes the scale-specific model
being tested.

## HCT116 H3K27ac HiChIP training

The following models use the same 10-kb multi-scale architectures, with HCT116
H3K27ac HiChIP as the target and the matched H3K27ac ChIP-seq bigWig as the
epigenomic input. They are stored separately from the HFFc6 Micro-C models.

### 2-Mb HiChIP model

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres=gpu:h100:1 -c 16 --mem=120G \
  -J epifold_hichip_2m \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
    --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw \
    --target_normalization log2 \
    --window_size 2000000 --resolution 10000 \
    --val_chroms chr10 --test_chroms chr11,chr12 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --random_samples_per_epoch 3000 \
    --max_epochs 200 --patience 10 --learning_rate 0.0003 \
    --batch_size 4 --num_workers 10 \
    --devices 0 --precision bf16-mixed --seed 42 \
    --model_params manuscript/multi-scale/epifold_config_2m.yaml \
    --output_dir tmp/multi-scale/models/v2/epifold_hct116_hichip_h3k27ac_2m
```

### 4-Mb HiChIP model

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres=gpu:h100:1 -c 16 --mem=120G \
  -J epifold_hichip_4m \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
    --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw \
    --target_normalization log2 \
    --window_size 4000000 --resolution 10000 \
    --val_chroms chr10 --test_chroms chr11,chr12 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --random_samples_per_epoch 3000 \
    --max_epochs 200 --patience 10 --learning_rate 0.0003 \
    --batch_size 2 --num_workers 10 \
    --devices 0 --precision bf16-mixed --seed 42 \
    --model_params manuscript/multi-scale/epifold_config_4m.yaml \
    --output_dir tmp/multi-scale/models/v2/epifold_hct116_hichip_h3k27ac_4m
```

### 8-Mb HiChIP model

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres=gpu:h100:1 -c 16 --mem=120G \
  -J epifold_hichip_8m \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
    --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw \
    --target_normalization log2 \
    --window_size 8000000 --resolution 10000 \
    --val_chroms chr10 --test_chroms chr11,chr12 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --random_samples_per_epoch 3000 \
    --max_epochs 200 --patience 10 --learning_rate 0.0003 \
    --batch_size 2 --num_workers 10 \
    --devices 0,1 --precision bf16-mixed --seed 42 \
    --model_params manuscript/multi-scale/epifold_config_8m.yaml \
    --output_dir tmp/multi-scale/models/v2/epifold_hct116_hichip_h3k27ac_8m
```

### 10-Mb HiChIP model

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres=gpu:h100:1 -c 16 --mem=120G \
  -J epifold_hichip_10m \
  env PYTHONPATH=src \
  /gpfs/projects/p32700/conda_envs/epifold/bin/python \
  -m epifold.training.train \
    --cool_files manuscript/data/hichip/cool/HCT116-H3K27ac_240126.mcool \
    --bw_files manuscript/data/chipseq/bigwig/HCT116-H3K27ac_ENCFF340TPS.cpm.bw \
    --target_normalization log2 \
    --window_size 10000000 --resolution 10000 \
    --val_chroms chr10 --test_chroms chr11,chr12 \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --random_samples_per_epoch 3000 \
    --max_epochs 200 --patience 10 --learning_rate 0.0003 \
    --batch_size 1 --accumulate_grad_batches 2 --num_workers 10 \
    --devices 0,1 --precision bf16-mixed --seed 42 \
    --model_params manuscript/multi-scale/epifold_config_10m.yaml \
    --output_dir tmp/multi-scale/models/v2/epifold_hct116_hichip_h3k27ac_10m
```


## Evaluation design

Two complementary evaluations are required:

1. **Full-window evaluation** measures whether each model can reconstruct its
   complete native output. These metrics answer how accurately EpiFold predicts
   contacts over 2–10 Mb, but scores across matrix sizes are descriptive rather
   than strictly matched.
2. **Matched-center evaluation** expands the same 2-Mb test intervals to every
   input scale and evaluates only the central 2-Mb prediction. These scores
   isolate the effect of additional genomic context because targets, genomic
   loci, output size, and metric parameters are identical across models.

For SCC, convert `log2(count + 1)` predictions back with `exp2(x) - 1` before
calculation. The earlier scripts used `exp2(x)`, which adds a uniform pseudocount
and is therefore not the exact inverse transformation. Report SCC with a fixed
smoothing radius and maximum distance for the matched comparison, alongside
log-space MSE/Pearson and linear-space insulation-score Pearson.

After all four models finish, run prediction, metric, and figure scripts from
this directory. Generated arrays and figures are written under
`manuscript/multi-scale/results/v2/`; model checkpoints remain under `tmp/`.
