# Compare the performance of EpiFold model and Orca model

- reference paper: [Sequence-based modeling of three-dimensional genome architecture from kilobase to chromosome scale](https://www.nature.com/articles/s41588-022-01065-4#code-availability)
- code repository: [Orca](https://github.com/jzhoulab/orca)

## environment setup

```bash

```

## Download the data used in the Orca paper

```bash
mkdir -p tmp/orca/data
wget https://zenodo.org/record/6234936/files/resources_core.tar.gz -O tmp/orca/data/resources_core.tar.gz
wget https://zenodo.org/record/6234936/files/resources_mcools.tar.gz -O tmp/orca/data/resources_mcools.tar.gz
wget https://zenodo.org/record/4594676/files/resources_extra.tar.gz -O tmp/orca/data/resources_extra.tar.gz

tar -xvzf tmp/orca/data/resources_core.tar.gz -C tmp/orca/data/
tar -xvzf tmp/orca/data/resources_mcools.tar.gz -C tmp/orca/data/
tar -xvzf tmp/orca/data/resources_extra.tar.gz -C tmp/orca/data/
```