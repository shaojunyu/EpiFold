# Akita Model Training & Evaluation

- **Akita code repo**: https://github.com/calico/basenji/tree/master/manuscripts/akita
- **Akita paper**: https://www.nature.com/articles/s41592-020-0958-x

## Data & Model Details

| Item | Description |
|------|-------------|
| **Dataset** | Two Micro-C datasets from the 4D Nucleome project |
| **Cell lines** | HFF and H1hESC |
| **Resolution** | 2048 |
| **Input window size** | 1048576 (2048 × 512) |
| **Prediction output size** | 448 × 448 (crop: 32 each side) |

> **Training configurations**: https://github.com/calico/basenji/tree/master/manuscripts/akita/data

## Environment Setup

> Some Python packages in the Akita repo are too old for CUDA 12 environments. Modified code for compatibility is provided.

```bash
mkdir -p tmp/akita
cd tmp/akita
git clone https://github.com/calico/basenji.git basenji

# update the environment.yml to use python 3.9 and tensorflow-gpu 2.8

conda create -n basenji python=3.9 tensorflow-gpu=2.8 -c default -c conda-forge -c nvidia
conda activate basenji
cd basenji
# conda env create -f environment.yml
# conda install tensorflow-gpu=2.8
pip install -r requirements.txt
python setup.py develop --no-deps

# Test installation
export BASENJIDIR=~/EpiFold/tmp/akita/basenji
export PATH=$BASENJIDIR/bin:$PATH
export PYTHONPATH=$BASENJIDIR:$PYTHONPATH
python -c "import basenji; print(basenji)"
```

## Training & Evaluation

1. `akita_training.ipynb`: Train the Akita model on the HFF cell line
2. `akita_pred.py`: Predict the contact maps on the test set (chr11 and chr12) using the trained model
3. `akita_eval.ipynb`: Evaluate the predictions using Pearson correlation and distance correlation metrics
