# EpiFold manuscript guide

## Benchmark models

The Zenodo draft has reserved version DOI `10.5281/zenodo.24950223`. The DOI will resolve after the authors publish it. Each model and its example can be downloaded as individual files. The record README links to the matching GitHub revision for installation and inference. `tracks/TRACKS.tsv` lists the full hg38 inputs in model channel order, with preprocessing and source identifiers. IMR90 uses two bigWigs. HFF uses seven bigWigs and a whole-genome BED encoding 22 binary annotation tracks. The DNA-only model uses the hg38 reference sequence.

| Model directory under `models/` | Figure 1 condition and inputs, in channel order | Full output per locus | Benchmark evaluation |
|---|---|---|---|
| `akita-sequence` | Matched, 1,048,576 bp DNA (A/C/G/T) | HFF and H1ESC, each 448 × 448 at 2,048 bp, log observed/expected | Center 448 bins after removing 32 bins per edge |
| `corigami-imr90` | Matched, 2,097,152 bp DNA, ATAC (log1p), CTCF log2FC (as supplied) | IMR90, 256 × 256 at 8,192 bp effective bin size, log1p contacts | Full output, insulation-profile Pearson and SCC |
| `orca-hff` | Optimized, 4,000,000 bp DNA, seven log1p bigWigs, then 22 binary Orca HFF tracks | HFF, 1,000 × 1,000 at 4,000 bp, log observed/expected | Center 250 bins on each axis, slice `375:625` |

Download the inference weights and JSON architecture from `models/<model>/`. The matching `examples/<model>/` holds test intervals, a preprocessed example and its reference prediction. Genome-wide inputs are grouped under `tracks/imr90/` and `tracks/hff/`. The independently downloadable Figure 1 score tables are in `benchmark/figure1/`. `example-output.npy` contains the full output in task-first order. `benchmark-reference.npy` contains the archived Figure 1 model prediction for comparison. The paired experimental target is in `experimental-target.npy` on the same evaluation grid as the archived prediction. Source data accessions are listed in manuscript Supplementary Table 1. Orca uses the ordered feature list from its [processed resources](https://zenodo.org/records/6234936). IMR90 inputs come from [C.Origami](https://zenodo.org/records/7226561), with 4DNFIJTOIGOI as the primary evaluation target.

## Find a workflow by figure

| Figure | Experiment | Code and inputs |
|---|---|---|
| 1 | Compare matched inputs and optimized EpiFold models with published predictors | [Evaluation code and full model manifest](benchmark/figure1/), [Akita](benchmark/akita/), [Orca](benchmark/orca/), [C.Origami](benchmark/corigami/) |
| 2 | Vary genomic context at fixed contact-map resolution | [Multi-scale prediction, metrics and configurations](multi-scale/), [HiChIP scale comparison](HiChIP/multi_scale_models/) |
| 3 | Compare sequence-only and matched ChIP inputs across six assays | [Multi-modal predictions and distance-stratified metrics](multi-modal/), [HiChIP](HiChIP/), [ChIA-PET](ChIA-PET/) |
| 4 | Predict contacts between pairs of chromosomes | [Interval generation, trans training and batch prediction](inter-chrom/) |
| 5 | Evaluate patient-specific copy number in H3K27ac HiChIP | [TCGA data preparation and evaluation](TCGA_HiChIP/TCGA_HiChIP.md) |

Additional analyses include [Akita sequence perturbations](benchmark/akita/README.md), [structural-variant junctions](SV-translocation/README.md) and [variant effects at iQTL loci](iQTL/README.md). Each workflow lists its own data dependencies. Use the training entry point in the top-level README for new experiments.

## Recalculate the Figure 1 summary

The release includes region-level scores and evaluation parameters under `benchmark/figure1/`. From the repository root with `PYTHONPATH=src`, run:

```bash
python manuscript/benchmark/figure1/summarize.py --workspace /path/to/downloads/benchmark/figure1
```

The three `evaluate_*.py` scripts show how the underlying scores were computed from the original arrays. Their paths correspond to the benchmark-specific workspaces and require full predictions and targets. Akita and Orca use pixel Pearson on log observed/expected values. C.Origami uses 30-bin insulation profiles after conversion to linear contacts and includes a sensitivity analysis against released NPZ targets.

## Code and data availability

The source code and training configurations are maintained in the [EpiFold repository](https://github.com/shaojunyu/EpiFold/tree/dev). The version-specific Zenodo identifier reserved for the three Figure 1 models, example inputs and predictions, test intervals and region-level benchmark scores is `10.5281/zenodo.24950223`. Cite this version in the paper after the record is published. Supplementary Table 1 lists the original datasets and accession numbers.
