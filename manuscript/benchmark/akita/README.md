# Compare the performance of Akita

- reference paper: [Predicting 3D genome folding from DNA sequence with Akita](https://www.nature.com/articles/s41592-020-0958-x)
- code repository: [Akita](https://github.com/calico/basenji/tree/master/manuscripts/akita)

## Download the data used in the Akita paper

- two Micro-C datasets from the 4D Nucleome project, two cell lines: HFF and H1hESC
- Akita model
  - resolution: 2048
  - span size: 1048576 (2048 * 512)
- training configurations: <https://github.com/calico/basenji/tree/master/manuscripts/akita/data>

```bash
mkdir -p tmp/akita/data/cool_files
# found data url from https://nbviewer.org/github/gfudenberg/basenji/blob/master/manuscripts/akita/tutorial.ipynb
# https://storage.googleapis.com/basenji_hic/tutorials/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool
# https://storage.googleapis.com/basenji_hic/tutorials/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool
wget -O tmp/akita/data/cool_files/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool https://storage.googleapis.com/basenji_hic/tutorials/coolers/HFF_hg38_4DNFIP5EUOFX.mapq_30.2048.cool
wget -O tmp/akita/data/cool_files/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool https://storage.googleapis.com/basenji_hic/tutorials/coolers/H1hESC_hg38_4DNFI1O6IL1Q.mapq_30.2048.cool

```

## Predict using the akita model

```bash
git clone https://github.com/calico/basenji.git tmp/akita/basenji
cd tmp/akita/basenji
conda create -n basenji python=3.9 tensorflow-gpu=2.8 -c default -c conda-forge -c nvidia
conda activate basenji
# update the environment.yml to use python 3.9 and tensorflow-gpu 2.8
# conda env create -f environment.yml
# conda install tensorflow-gpu=2.8
pip install -r requirements.txt
python setup.py develop --no-deps

# Download the model
cd manuscripts/akita
sh get_model.sh
sh get_data.sh

# modify the explore_model.ipynb to load the downloaded model and predict on the two Micro-C datasets
# also generate the train/val/test numpy files for EpiFold training
```