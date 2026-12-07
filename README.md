<p align="center"><img src="imgs/epifold_icon.png" alt="EpiFold" width="220"></p>

# EpiFold

EpiFold predicts cis and trans chromatin contact maps from DNA sequence and optional genomic tracks. The [manuscript guide](manuscript/README.md) maps each main figure to its workflow and describes the three pretrained cis benchmark models.

## Install

From the repository root on Linux, use Python 3.12. The development environment uses PyTorch 2.6 and CUDA 12.4. CPU inference is supported.

```bash
conda create -n epifold python=3.12 -y
conda activate epifold
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python -m epifold.predict --help
python -m epifold.training.train --help
```

## Predict a test locus

Download `models/akita-sequence/{config.json,weights.pt}` and `examples/akita-sequence/{example.npy,benchmark-reference.npy}` from the Zenodo record listed in the [model index](manuscript/README.md#benchmark-models). Preserve these directories under your working directory. The example contains all inputs for one held-out hg38 interval.

```bash
python -m epifold.predict --model models/akita-sequence --input examples/akita-sequence/example.npy --output prediction.npy
python - <<'PY'
import numpy as np
import matplotlib.pyplot as plt
y = np.load("prediction.npy")
assert y.shape == (2, 448, 448)  # HFF then H1ESC
ref = np.load("examples/akita-sequence/benchmark-reference.npy")
for prediction, archived in zip(y, ref):
    assert np.corrcoef(prediction.ravel(), archived.ravel())[0, 1] > 0.99
plt.imsave("hff.png", y[0], cmap="RdBu_r", vmin=-2, vmax=2)
PY
```

To predict directly from coordinates, install hg38 in the genomepy directory used by gReLU. Provide a zero-based, half-open interval of the model's exact input length. For the IMR90 model, supply ATAC followed by CTCF. The CLI applies the transforms recorded in the model config.

```bash
python -m epifold.predict --model models/corigami-imr90 \
  --region chr15 23400000 25497152 --bigwig /path/to/atac.bw /path/to/ctcf_log2fc.bw \
  --output imr90.npy
```

## Train and use your own checkpoint

Prepare hg38 and a cooler at the requested resolution. For fixed windows, provide a CSV with columns `chrom,start,end`, aligned to bins and of equal length. The trainer splits by chromosome. Include training chromosomes as well as the requested validation and test chromosomes. For random windows use `--random_samples_per_epoch` in place of `--intervals_file`.

```bash
python -m epifold.training.train --cool_files /path/to/hff.2048.cool \
  --intervals_file /path/to/windows.csv --window_size 1048576 --resolution 2048 \
  --target_normalization akita --target_crop_size 32 --val_chroms chr10 --test_chroms chr11,chr12 \
  --model_params manuscript/benchmark/akita/epifold_config.yaml --devices 0 --output_dir runs/hff

python -m epifold.predict --checkpoint /path/to/trained.ckpt \
  --region chr11 94226432 95275008 --output hff.npy
```

Use a GPU for full training. For a small local run, select `--devices cpu --num_workers 0 --batch_size 1`. The [trans workflow](manuscript/inter-chrom/README.md) covers paired windows, training and batch prediction.

## Manuscript

*EpiFold predicts chromatin organization across genomic scales and biological settings*. Shaojun Yu and Josiah Hiu-yuen Wong (equal contribution), Hengqiang Zhao, and Feng Yue.
