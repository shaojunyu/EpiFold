# Inter-chromosomal contact prediction

This workflow trains EpiFold on pairs of 10 Mb regions from different
chromosomes at 100 kb resolution. The final model uses bidirectional
cross-attention, explicit pairwise interaction features, and an auxiliary
compact-hotspot loss.

## 1. Generate fixed intervals

```bash
PYTHONPATH=src python scripts/preprocess_inter.py \
    --cool_file manuscript/data/HCT116_inter/4DNFILP99QJS.mcool \
    --resolution 100000 \
    --block_size 10000000 \
    --n_layers 10 \
    --chroms chr1,chr2,chr7,chr12 \
    --split_strategy region_random \
    --only_autosomes \
    --output_dir manuscript/inter-chrom/intervals_subset_chr1_2_7_12
```

The output directory contains `train.csv`, `val.csv`, and `test.csv`. These
generated interval files are intentionally ignored by Git.

## 2. Train the final model

```bash
PYTHONPATH=src python -m epifold.training.train \
    --inter_mode \
    --model_params manuscript/inter-chrom/epifold_inter_v2_pairwise.yaml \
    --cool_files manuscript/data/HCT116_inter/4DNFILP99QJS.mcool \
    --bw_files manuscript/data/HCT116_inter/4DNESQFVWLTG/4DNFIDFMNZT4.bw \
    --resolution 100000 \
    --window_size 10000000 \
    --target_normalization log2 \
    --shift_prob 0 \
    --max_seq_shift 0 \
    --rc_prob 0 \
    --inter_intervals_dir manuscript/inter-chrom/intervals_subset_chr1_2_7_12 \
    --batch_size 1 \
    --devices 0,1 \
    --precision bf16-mixed \
    --num_workers 10 \
    --pearson_loss_weight 0.5 \
    --hotspot_loss_weight 1.0 \
    --hotspot_mode patch \
    --hotspot_min_target 3.4594316 \
    --hotspot_patch_size 5 \
    --hotspot_background_size 11 \
    --hotspot_min_pixels 3 \
    --hotspot_min_span 2 \
    --hotspot_donut_enrichment 0.5 \
    --hotspot_stripe_enrichment 0.25 \
    --max_epochs 50 \
    --patience 10 \
    --warmup_epochs 3 \
    --learning_rate 0.0003 \
    --weight_decay 0.01 \
    --compile \
    --output_dir tmp/inter-chrom/v2_subset_chr1_2_7_12_pairwise_patch_hotspot
```

For `log2(count + 1)` targets, `3.4594316` corresponds to a raw contact count
of 10. The patch detector selects compact 5x5 regions enriched over an 11x11
donut and over horizontal and vertical backgrounds.

## 3. Predict and generate figures

The interval CSV must contain:

```text
chrom1,start1,end1,chrom2,start2,end2
```

```bash
PYTHONPATH=src python scripts/batch_predict_inter.py \
    --checkpoint path/to/checkpoint.ckpt \
    --cool_file manuscript/data/HCT116_inter/4DNFILP99QJS.mcool \
    --bw_file manuscript/data/HCT116_inter/4DNESQFVWLTG/4DNFIDFMNZT4.bw \
    --resolution 100000 \
    --csv path/to/regions.csv \
    --outdir path/to/predictions \
    --publication \
    --pdf path/to/predictions/contact_maps.pdf
```

Publication mode produces 300 dpi two-panel PNGs and a multi-page PDF with a
shared raw-count color scale of 0-20.
