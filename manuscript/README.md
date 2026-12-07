# EpiFold manuscript guide

## Benchmark models

The Zenodo draft has reserved version DOI `10.5281/zenodo.24950223`. The DOI will resolve after the authors publish it. The record contains nine distinct Figure 1 EpiFold models and four Figure 2 models. Download `catalog.json` for a model-by-model example interval and reference prediction. Each `models/<name>/config.json` specifies its ordered bigWigs, transforms, auxiliary channel names and number of base pairs. The matching `weights.pt` holds its inference weights.

| Experiment | Matched model | Optimized model |
|---|---|---|
| Figure 1, Akita HFF and H1ESC | `akita-sequence` (shared, two outputs) | `akita-hff-optimized`, `akita-h1esc-optimized` |
| Figure 1, Orca HFF | `orca-hff-matched` | `orca-hff` |
| Figure 1, Orca H1ESC | `orca-h1esc-matched` | `orca-h1esc-optimized` |
| Figure 1, C.Origami IMR90 | `corigami-imr90` | `corigami-imr90-optimized` |

Figure 2 uses `hff-2m`, `hff-4m`, `hff-8m`, and `hff-10m` at 10-kb resolution. All four take hg38 DNA and the same seven HFF bigWigs with their values as supplied. Their example windows share a center at chr11:99,000,000. The archive contains the predicted and observed maps from this locus and the evaluation windows for each scale. For a quick Figure 2 run, download the 10-Mb input at `examples/hff-10m/example.npy`. Its central 2, 4 and 8 Mb are the inputs to the shorter models. For example, `x[:, 4_000_000:6_000_000]` is the 2-Mb input. Genome-wide prediction inputs live under `reference/hg38/` and `tracks/{hff,h1esc,imr90}/`. Orca models use the cell-specific BED annotations and ordered feature names. The final 4-Mb H1ESC Orca model uses DNA and 32 binary annotations. The 4-Mb HFF Orca model adds seven continuous tracks. The third-party benchmark predictors are identified in the Figure 1 workflow.

Three starter examples also include preprocessed inputs:

| Model directory under `models/` | Figure 1 condition and inputs, in channel order | Full output per locus | Benchmark evaluation |
|---|---|---|---|
| `akita-sequence` | Matched, 1,048,576 bp DNA (A/C/G/T) | HFF and H1ESC, each 448 × 448 at 2,048 bp, log observed/expected | Center 448 bins after removing 32 bins per edge |
| `corigami-imr90` | Matched, 2,097,152 bp DNA, ATAC (log1p), CTCF log2FC (as supplied) | IMR90, 256 × 256 at 8,192 bp effective bin size, log1p contacts | Full output, insulation-profile Pearson and SCC |
| `orca-hff` | Optimized, 4,000,000 bp DNA, seven log1p bigWigs, then 22 binary Orca HFF tracks | HFF, 1,000 × 1,000 at 4,000 bp, log observed/expected | Center 250 bins on each axis, slice `375:625` |

Download the inference weights and JSON architecture from `models/<model>/`. For these three starter models, `examples/<model>/` also holds test intervals and a ready-to-use input array. The independently downloadable Figure 1 score tables are in `benchmark/figure1/`. `example-output.npy` contains the full output in task-first order. `benchmark-reference.npy` contains the archived Figure 1 model prediction for comparison. The paired experimental target is in `experimental-target.npy` on the same evaluation grid as the archived prediction. Source data accessions are listed in manuscript Supplementary Table 1. Orca uses the ordered feature list from its [processed resources](https://zenodo.org/records/6234936). IMR90 inputs come from [C.Origami](https://zenodo.org/records/7226561), with 4DNFIJTOIGOI as the primary evaluation target.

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

The draft reserves version DOI `10.5281/zenodo.24950223`. After publication, use the following text for the manuscript's **Code and data availability** section.

> EpiFold source code, training configurations and figure analysis scripts are available on GitHub (https://github.com/shaojunyu/EpiFold). The EpiFold weights used in Figures 1 and 2, genome-wide prediction inputs, held-out intervals and example predictions are available on Zenodo (https://doi.org/10.5281/zenodo.24950223). Supplementary Table 1 identifies the original experimental datasets and third-party benchmark resources.
