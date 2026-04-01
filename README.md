<p align="center">
	<img src="imgs/epifold_icon.png" alt="EpiFold icon" width="300" />
</p>

# EpiFold

Predicting distal regulatory contacts from DNA sequences and epigenetic features using deep learning.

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
# check the GPU availability
python3 -c "import torch; print(torch.cuda.is_available())"
```

## Authors

- Shaojun Yu ([shaojun.yu@northwestern.edu](mailto:shaojun.yu@northwestern.edu))