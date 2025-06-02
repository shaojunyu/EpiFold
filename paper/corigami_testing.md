# Test C.Origami model on our dataset

- [https://github.com/tanjimin/C.Origami](https://github.com/tanjimin/C.Origami)

```bash
cd tmp
git clone https://github.com/tanjimin/C.Origami.git

conda activate corigami
export PYTHONPATH=$PYTHONPATH:/home/syu/data1/EpiFold/tmp/C.Origami/src

# preprocess H3K27ac data
python tmp/C.Origami/src/corigami/preprocessing/cool2npy.py --no-balance paper/data/hichip/cool/DLD1-H3K27ac_231113.mcool tmp/C.Origami_test/DLD1-H3K27ac/DLD1/hic_matrix

# preprocess H3K27me3 data
python tmp/C.Origami/src/corigami/preprocessing/cool2npy.py --no-balance paper/data/hichip/cool/DLD1-H3K27me3_231108.mcool tmp/C.Origami_test/DLD1-H3K27me3_data

# change the code tmp/C.Origami/src/corigami/training/main.py
```python
genomic_features = {'ctcf_log2fc' : {'file_name' : 'ctcf_log2fc.bw',
                                             'norm' : None },
                            'atac' : {'file_name' : 'atac.bw',
                                             'norm' : 'log' }}
# ->
genomic_features = {
            "H3K27ac.bw": {"file_name": "H3K27ac.bw", "norm": None},
        }

# num_genomic_features = 2 -> num_genomic_features = 1
```

```bash
python tmp/C.Origami/src/corigami/training/main.py --data-root tmp/C.Origami_test/DLD1-H3K27ac --num-gpu 1 --celltype DLD1
```
