
### Reimplementation of Akita using pytorch

- commit: `cc379a3`

```bash
python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/sequences.bed \
    --batch_size 2 \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool,tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/MicroC_1MB_multitask_Sep24 \
    --learning_rate 0.0003 --target_normalization ove --target_crop_size 32 \
    --window_size 1_048_576 --max_epochs 100 --devices 0
```

Successful runs:

- tmp/akita/EpiFold/MicroC_1MB_multitask_Sep30_LR_0003
- no sym2d

### output shape

```bash
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/sequences.bed \
    --batch_size 2 \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool,tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/MicroC_1MB_multitask_Nov12_shape_upper_tri \
    --learning_rate 0.0003 --target_normalization ove --target_crop_size 32 \
    --window_size 1_048_576 --max_epochs 100 --devices 0 --diagonal_offset 2 --target_shape upper_tri

srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:a100:1 -c 16 --mem 80G \
    python paper/src/train.py \
    --model_params paper/src/model_config_Akita.yaml \
    --intervals_file tmp/akita/sequences.bed \
    --batch_size 2 \
    --cool_file tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool,tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool \
    --output_dir tmp/akita/EpiFold/MicroC_1MB_multitask_Nov12_shape_matrix \
    --learning_rate 0.0003 --target_normalization ove --target_crop_size 32 \
    --window_size 1_048_576 --max_epochs 100 --devices 0 --diagonal_offset 2 --target_shape matrix
```
