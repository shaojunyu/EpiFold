# Benchmark models

Run `akita-sequence`, the Figure 1 EpiFold model trained on the Akita task, with the three files below. It predicts HFF and H1ESC contact maps from one DNA sequence. The example runs on CPU and includes the encoded sequence.

1. From the EpiFold repository root, install the code in a Python 3.12 environment:

   ```bash
   python -m pip install -e .
   ```

2. Download these three files from the [Zenodo record](https://doi.org/10.5281/zenodo.24950223) and preserve their paths under `data/`. The DOI becomes public when the authors publish the draft.

   ```text
   data/models/akita-sequence/config.json
   data/models/akita-sequence/weights.pt
   data/examples/akita-sequence/example.npy
   ```

3. Run the prediction and check the output shape:

   ```bash
   epifold-predict --model data/models/akita-sequence \
     --input data/examples/akita-sequence/example.npy \
     --device cpu --output prediction.npy
   python -c 'import numpy as np; print(np.load("prediction.npy").shape)'
   ```

The expected shape is `(2, 448, 448)`. The first map is HFF and the second is H1ESC, at 2,048 bp per bin. To try the same commands with another preprocessed example, replace `akita-sequence` in all three paths with `corigami-imr90` or `orca-hff`. For other loci or the Figure 2 models, see the [coordinate-based prediction example](../README.md#run-a-released-model-from-coordinates).

## Code by figure

| Figure | Workflow |
|---|---|
| 1 · Benchmark comparisons | [Evaluation and model manifest](benchmark/figure1/) · [Akita](benchmark/akita/) · [Orca](benchmark/orca/) · [C.Origami](benchmark/corigami/) |
| 2 · Genomic context length | [Multi-scale HFF prediction and evaluation](multi-scale/) |
| 3 · Six chromatin interaction assays | [Sequence-only and ChIP model comparisons](multi-modal/) |
| 4 · Interchromosomal contacts | [Interval preparation, training and prediction](inter-chrom/) |
| 5 · Patient-specific copy number | [TCGA HiChIP data, training and evaluation](TCGA_HiChIP/TCGA_HiChIP.md) |
| Supplementary analyses | [Akita mutagenesis](benchmark/akita/figure4_epifold_ism.py) · [Structural variants](SV-translocation/) · [HiChIP context length](HiChIP/multi_scale_models/) |
