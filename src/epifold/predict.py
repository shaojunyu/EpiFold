"""Predict cis contact maps for one benchmark example or genomic interval."""

import argparse
from pathlib import Path

import numpy as np
import torch


from epifold.inference import Predictor, interval_input, load_checkpoint, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument(
        "--checkpoint", type=Path, help="Cis Lightning checkpoint from training"
    )
    weights.add_argument(
        "--model", type=Path, help="Model directory or downloaded *.config.json beside its *.weights.pt"
    )
    weights.add_argument("--name", help="Model name in the release catalog")
    parser.add_argument("--data-dir", type=Path, help="Directory containing catalog.json")
    parser.add_argument("--fasta", help="Reference FASTA for custom intervals")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--input", type=Path, help="Preprocessed channels × bp NPY, or NPZ with an array named x"
    )
    group.add_argument(
        "--region",
        nargs=3,
        metavar=("CHROM", "START", "END"),
        help="Zero-based half-open interval",
    )
    parser.add_argument(
        "--bigwig", nargs="+", default=[], help="Ordered bigWig paths from config.json"
    )
    parser.add_argument("--cnv", help="ASCAT segmentation file for CNV-trained models")
    parser.add_argument("--aux-bed")
    parser.add_argument("--aux-features")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output NPY array (tasks, bins, bins)",
    )
    args = parser.parse_args()
    if bool(args.name) != bool(args.data_dir):
        parser.error("Use --name and --data-dir together")
    if args.name:
        predictor = Predictor.from_release(args.data_dir, args.name, args.device)
    elif args.checkpoint:
        predictor = Predictor.from_checkpoint(args.checkpoint, args.device)
    else:
        predictor = Predictor.from_pretrained(args.model, args.device)
    if args.input:
        if args.bigwig or args.aux_bed or args.aux_features or args.cnv or args.fasta:
            parser.error("Track arguments require --region")
        x = np.load(args.input, allow_pickle=False)
        if isinstance(x, np.lib.npyio.NpzFile):
            with x as archive:
                x = archive["x"]
        prediction = predictor.predict(x)
    else:
        chrom, start, end = args.region
        prediction = predictor.predict_region(
            chrom, int(start), int(end), bigwigs=args.bigwig, aux_bed=args.aux_bed,
            aux_features=args.aux_features, cnv=args.cnv, fasta=args.fasta,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as stream:
        np.save(stream, prediction)


if __name__ == "__main__":
    main()
