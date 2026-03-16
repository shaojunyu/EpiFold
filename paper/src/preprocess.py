# Data preprocessing for the training and testing data
import argparse
import cooler
import os
import yaml
import numpy as np
import pandas as pd
import grelu.data.preprocess
from joblib import Parallel, delayed


def init_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Data preprocessing for EpiFold")
    parser.add_argument(
        "--cool_file",
        type=str,
        help="path to cool file or mcool file",
        required=True,
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=5000,
        help="resolution of the cool file",
    )
    parser.add_argument(
        "--balance",
        type=bool,
        default=False,
        help="whether to balance the Hi-C data",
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
        default=4_000_000,  # 4 Mb
        help="genome span size",
    )
    parser.add_argument(
        "--step_size",
        type=int,
        default=500_000,  # 500 kb
        help="step size",
    )
    parser.add_argument(
        "--diag_zero_rate",
        type=float,
        default=0.1,
        help="diagonal zero rate of a matrix, default is 0.1; Any window with diagonal zero rate larger than this value will be removed.",
    )
    parser.add_argument(
        "--only_autosomes",
        type=bool,
        default=False,
        help="whether to only use autosomes",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="directory to save models",
        required=True,
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=8,
        help="number of parallel jobs, -1 means using all available cores",
    )
    parser.add_argument(
        "--min_intervals",
        type=int,
        default=0,
        help="minimum number of intervals required to save output. If the count is lower, the script will exit without saving.",
    )
    return parser.parse_args()


def process_chromosome(chrom, mat, span_size, step_size, resolution, diag_zero_rate):
    """Process a single chromosome to generate intervals"""
    print(f"Processing {chrom['name']}")
    diag = mat.fetch(chrom["name"]).diagonal()

    x = np.arange(0, chrom["length"], step_size)
    # Snap starts to the nearest resolution boundary so that cooler
    # always returns a matrix of exactly (span_size // resolution) bins.
    x = (x // resolution) * resolution
    x = np.unique(x)  # remove duplicates after snapping
    x = pd.DataFrame(
        {
            "chrom": chrom["name"],
            "start": x,
            "end": x + span_size,
        }
    )
    x = x[x["end"] < chrom["length"]]

    x["diag_zero_rate"] = x["start"].apply(
        lambda start: (
            (diag[start // resolution : (start + span_size) // resolution] == 0).sum()
            / (span_size // resolution)
        )
    )

    # filter out regions lower signal rate
    x = x[x["diag_zero_rate"] < diag_zero_rate]

    return x


def generate_dataset(args: argparse.Namespace) -> dict:
    # check if the cool file is mcool or cool
    cool_type = "mcool" if args.cool_file.endswith(".mcool") else "cool"
    if cool_type == "mcool":
        # if mcool, we need to specify the resolution
        if not args.resolution:
            raise ValueError("Please specify the resolution for mcool files.")
        clr = cooler.Cooler(f"{args.cool_file}::/resolutions/{args.resolution}")
        print(f"Using resolution: {args.resolution}")
    else:
        # if cool, we can use the default resolution from the file, no resolution needed
        clr = cooler.Cooler(args.cool_file)
        print(f"Using default resolution: {clr.info['bin-size']}")

    mat = clr.matrix(balance=args.balance, sparse=True)

    # prepare parameters for parallel processing
    genome = args.genome
    resolution = args.resolution
    span_size = args.span_size
    step_size = args.step_size

    # get chromosome list
    chroms = [chrom for _, chrom in clr.chroms()[:].iterrows()]

    print(
        f"Processing {len(chroms)} chromosomes in parallel using {args.n_jobs} jobs..."
    )

    # parallel processing of chromosomes
    intervals_list = Parallel(n_jobs=args.n_jobs)(
        delayed(process_chromosome)(
            chrom, mat, span_size, step_size, resolution, args.diag_zero_rate
        )
        for chrom in chroms
    )

    # concatenate results
    intervals = pd.concat(intervals_list, ignore_index=True)
    print("filtering intervals out of genome ends")
    intervals = grelu.data.preprocess.filter_chrom_ends(data=intervals, genome=genome)

    if args.only_autosomes:
        print("Only using autosomes")
        autosomes = [f"chr{i}" for i in range(1, 23)] + [str(i) for i in range(1, 23)]
        intervals = intervals[intervals["chrom"].isin(autosomes)]
    print(f"Total intervals generated: {len(intervals)}")
    return {"intervals": intervals}


if __name__ == "__main__":
    args = init_args()
    result = generate_dataset(args)

    if len(result["intervals"]) < args.min_intervals:
        print(
            f"Warning: Only {len(result['intervals'])} intervals found, which is less than the minimum required ({args.min_intervals}). Skipping saving outputs."
        )
        exit(0)

    output_dir = args.output_dir
    # create output directory
    os.makedirs(output_dir, exist_ok=True)
    result["intervals"].to_csv(f"{output_dir}/intervals.csv", index=False)
    print("Data preprocessing completed.")

    # save arguments to a yaml file
    with open(f"{output_dir}/args.yaml", "w") as f:
        yaml.dump(vars(args), f)
