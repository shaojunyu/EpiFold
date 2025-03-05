import argparse
import os
import numpy as np
import pandas as pd
import sys
import cooler
import grelu.data.preprocess

# get the parent directory of the current file
script_dir = os.path.dirname(os.path.realpath(__file__))
# add parent directory to the sys.path
sys.path.append(os.path.join(script_dir, "../../src"))
import epifold.data.dataset
from epifold.utils import five_fold_config


def init_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mcool_file",
        type=str,
        help="path to mcool file",
        required=True,
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=5000,
        help="resolution of the mcool file",
    )
    parser.add_argument(
        "--bw_file",
        type=str,
        help="path to chip-seq bigwig file",
    )
    parser.add_argument(
        "--genome",
        type=str,
        default="hg38",
        help="genome version",
    )
    parser.add_argument(
        "--span_size",
        type=int,
        default=4 * 10**6,  # 4 Mb
        help="genome span size",
    )
    parser.add_argument(
        "--step_size",
        type=int,
        default=100_000,  # 100 kb
        help="step size",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        help="directory to save models",
        required=True,
    )
    parser.add_argument(
        "--use_fold",
        type=str,
        default="fold0",
        help="fold to use for training",
    )
    return parser.parse_args()


def init_dataset(args: argparse.Namespace) -> dict:
    # mcool_file = "./data/hichip/cool/DLD1-H3K27ac_231113.mcool"
    # bw_file = "data/chip-seq/bigwig/DLD1-H3K27ac_220204.cpm.bw"
    # bw_max_clip = 10
    # genome = "hg38"
    # resolution = 5000
    # receptive_field = 4_000_000  # 4 Mb
    # step = 100_000  # 50 kb
    mcool_file = args.mcool_file
    bw_file = args.bw_file
    # bw_max_clip = get_signal_quantile(bw_file, 0.99)
    bw_max_clip = 10
    genome = args.genome
    resolution = args.resolution
    span_size = args.span_size
    step_size = args.step_size

    val_chroms = five_fold_config(args.use_fold)["val_chroms"]
    test_chroms = five_fold_config(args.use_fold)["test_chroms"]

    # Open a cooler file
    clr = cooler.Cooler(f"{mcool_file}::/resolutions/{resolution}")
    mat = clr.matrix(balance=False, sparse=True)
    # generate intervals
    intervals = []
    start = 0
    for _, chrom in clr.chroms()[:].iterrows():
        diag = mat.fetch(chrom["name"]).diagonal()

        x = np.arange(start, chrom["length"], step_size)
        x = pd.DataFrame(
            {
                "chrom": chrom["name"],
                "start": x,
                "end": x + span_size,
            }
        )
        x = x[x["end"] < chrom["length"]]

        x["zero_rate"] = x["start"].apply(
            lambda x: (diag[x // resolution : (x + span_size) // resolution] == 0).sum()
            / (span_size // resolution)
        )

        # filter out regions with zero rate > 0.5
        x = x[x["zero_rate"] < 0.1]

        intervals.append(x)
    intervals = pd.concat(intervals)

    # remove blacklisted regions
    # intervals["start"] = intervals["start"] + 1
    intervals = grelu.data.preprocess.filter_chrom_ends(data=intervals, genome=genome)

    # intervals = intervals.sample(frac=0.01, random_state=1234)
    # filter intervals, only keep those in autochromosomes
    intervals = intervals[
        intervals["chrom"].isin(["chr" + str(i) for i in range(1, 23)])
    ]

    # split the regions into train, val, test
    val = intervals[intervals["chrom"].isin(val_chroms)].reset_index(drop=True)
    test = intervals[intervals["chrom"].isin(test_chroms)].reset_index(drop=True)
    train = intervals[~intervals["chrom"].isin(val_chroms + test_chroms)].reset_index(
        drop=True
    )
    print(intervals)
    print(
        f"total intervals: {len(intervals)}, train: {len(train)}, val: {len(val)}, test: {len(test)}"
    )


if __name__ == "__main__":
    args = init_args()
    print(args)
    init_dataset(args)
