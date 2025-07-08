# EpiFold

Predicting distal regulatory contacts from DNA sequences using deep learning.

## Environment setup

### Prerequisites

All the code is developed and tested on a Linux machine with the following environment:

- Ubuntu 22.04
- CUDA 12.4

```bash
conda create -n epifold python=3.12
conda activate epifold
pip3 install -r requirements.txt

# check the installation
python3 -c "import torch; print(torch.__version__)"
# check the CUDA version
python3 -c "import torch; print(torch.version.cuda)"
```

## Authors

- Shaojun Yu ([shaojun.yu@northwestern.edu](mailto:shaojun.yu@northwestern.edu))

## TODO

- [ ] bf16/float16 support
- [ ] decoder, final dilation (16, 32, 64)?
- [ ] lora, quantization, pruning?

- [ ] Heterogeneous input channels (DNA + CHIP-seq + ATAC-seq). Normalization issue.
- [x] Add Crop to the dataset class, enable longer contexts.
- [x] use observed_over_expected as dataset targets. (https://github.com/calico/basenji/blob/master/bin/akita_data_read.py)