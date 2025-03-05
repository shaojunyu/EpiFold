# Data preprocessing for the training and testing data
import argparse
import cooler
import os
import yaml
import numpy as np
import pandas as pd
import grelu.data.preprocess


def init_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Data preprocessing for EpiFold")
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
        "--diag_zero_rate",
        type=float,
        default=0.1,
        help="diagonal zero rate of a matrix, default is 0.1; Any window with diagonal zero rate larger than this value will be removed.",
    )
    parser.add_argument(
        "--only_autosomes",
        type=bool,
        default=True,
        help="whether to only use autosomes",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="directory to save models",
        required=True,
    )

    return parser.parse_args()


def generate_dataset(args: argparse.Namespace) -> dict:
    clr = cooler.Cooler(f"{args.mcool_file}::/resolutions/{args.resolution}")
    mat = clr.matrix(balance=args.balance, sparse=True)
    # generate intervals
    intervals = []
    start = 0
    mcool_file = args.mcool_file
    bw_max_clip = 10
    genome = args.genome
    resolution = args.resolution
    span_size = args.span_size
    step_size = args.step_size

    for _, chrom in clr.chroms()[:].iterrows():
        print(f"Processing {chrom['name']}")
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

        x["diag_zero_rate"] = x["start"].apply(
            lambda x: (diag[x // resolution : (x + span_size) // resolution] == 0).sum()
            / (span_size // resolution)
        )

        # filter out regions lower signal rate
        x = x[x["diag_zero_rate"] < args.diag_zero_rate]

        intervals.append(x)
    intervals = pd.concat(intervals)
    intervals = grelu.data.preprocess.filter_chrom_ends(data=intervals, genome=genome)
    if args.only_autosomes:
        print("Only using autosomes")
        intervals = intervals[
            intervals["chrom"].isin(["chr" + str(i) for i in range(1, 23)])
        ]

    # fetch Hi-C data
    # mat = intervals.apply(
    #     lambda x: mat.fetch(f"{x['chrom']}:{x['start']}-{x['end']}"), axis=1
    # )

    return {"intervals": intervals}


if __name__ == "__main__":
    args = init_args()
    result = generate_dataset(args)

    output_dir = args.output_dir
    # create output directory
    os.makedirs(output_dir, exist_ok=True)
    result["intervals"].to_csv(f"{output_dir}/intervals.csv", index=False)
    print("Data preprocessing completed.")

    # save arguments to a yaml file
    with open(f"{output_dir}/args.yaml", "w") as f:
        yaml.dump(vars(args), f)
