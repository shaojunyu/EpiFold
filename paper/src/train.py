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
        "--intervals_file",
        type=str,
        help="path to the interval file",
        required=True,
    )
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
        "--balance",
        type=bool,
        default=False,
        help="whether to balance the Hi-C data",
    )
    parser.add_argument(
        "--bw_files",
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
        "--output_dir",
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
    intervals = pd.read_csv(args.intervals_file)
    val_chroms = five_fold_config(args.use_fold)["val_chroms"]
    test_chroms = five_fold_config(args.use_fold)["test_chroms"]

    # split the regions into train, val, test
    val = intervals[intervals["chrom"].isin(val_chroms)].reset_index(drop=True)
    test = intervals[intervals["chrom"].isin(test_chroms)].reset_index(drop=True)
    train = intervals[~intervals["chrom"].isin(val_chroms + test_chroms)].reset_index(
        drop=True
    )
    print(
        f"total intervals: {len(intervals)}, train: {len(train)}, val: {len(val)}, test: {len(test)}"
    )


if __name__ == "__main__":
    args = init_args()
    # print(args)
    init_dataset(args)
