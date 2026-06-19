```bash
# 2M Model
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J HFFc6_epifold_2M \
    env PYTHONPATH=src python -m epifold.training.train \
    --cool_files manuscript/data/HFFc6/HFFc6_MicroC_4DNEX5F27GL2.mcool \
    --target_normalization log2 \
    --window_size 2_000_000 --resolution 10_000 \
    --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --batch_size 2 \
    --precision 16-mixed \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/multi-scale/epifold_config.yaml \
    --output_dir tmp/multi-scale/HFFc6_2M \
    --pearson_loss_weight 0 &

# 4M Model
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J corigami_epifold_4M \
    env PYTHONPATH=src python -m epifold.training.train \
    --cool_files manuscript/data/HFFc6/HFFc6_MicroC_4DNEX5F27GL2.mcool \
    --target_normalization log2 \
    --window_size 4_000_000 --resolution 10_000 \
    --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --batch_size 2 \
    --precision 16-mixed \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/multi-scale/epifold_config.yaml \
    --output_dir tmp/multi-scale/HFFc6_4M \
    --pearson_loss_weight 0 &

# 8M Model
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J corigami_epifold_8M \
    env PYTHONPATH=src python -m epifold.training.train \
    --cool_files manuscript/data/HFFc6/HFFc6_MicroC_4DNEX5F27GL2.mcool \
    --target_normalization log2 \
    --window_size 8_000_000 --resolution 10_000 \
    --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --batch_size 1 \
    --accumulate_grad_batches 2 \
    --precision 16-mixed \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/multi-scale/epifold_config.yaml \
    --output_dir tmp/multi-scale/HFFc6_8M \
    --pearson_loss_weight 0

# 10M Model
srun -p gengpu -A p32700 -t 2-00:00:00 --gres gpu:h100:1 -c 16 --mem 120G \
    -J corigami_epifold_10M \
    env PYTHONPATH=src python -m epifold.training.train \
    --cool_files manuscript/data/HFFc6/HFFc6_MicroC_4DNEX5F27GL2.mcool \
    --target_normalization log2 \
    --window_size 10_000_000 --resolution 10_000 \
    --bw_files manuscript/data/HFFc6/H3K27ac_4DNFINRI6WOL.bw,manuscript/data/HFFc6/H3K4me1_4DNFI3WBAYI7.bw,manuscript/data/HFFc6/H3K4me3_4DNFIVYWZE1W.bw,manuscript/data/HFFc6/CTCF_ENCFF406SZM.bigWig,manuscript/data/HFFc6/H3K27me3_ENCFF792IOR.bigWig,manuscript/data/HFFc6/H3K36me3_ENCFF070SWD.bigWig,manuscript/data/HFFc6/H3K9me3_ENCFF690KUY.bigWig \
    --rc_prob 0.5 --shift_prob 1 --max_seq_shift 500 \
    --max_epochs 200 --patience 20 --learning_rate 0.0003 \
    --batch_size 1 \
    --accumulate_grad_batches 2 \
    --precision 16-mixed \
    --random_samples_per_epoch 3000 \
    --model_params manuscript/multi-scale/epifold_config.yaml \
    --output_dir tmp/multi-scale/HFFc6_10M \
    --pearson_loss_weight 0
```