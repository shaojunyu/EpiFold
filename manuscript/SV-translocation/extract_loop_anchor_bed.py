#!/usr/bin/env python3
"""Extract a merged binary loop-anchor BED from a BEDPE file."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import pyBigWig


def chrom_key(chrom: str) -> tuple[int, str]:
    bare = chrom.removeprefix("chr")
    order = {str(i): i for i in range(1, 23)} | {"X": 23, "Y": 24, "M": 25}
    return order.get(bare, 100), bare


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bedpe", required=True)
    parser.add_argument("--output_bed", required=True)
    parser.add_argument("--features_file", required=True)
    parser.add_argument("--feature_name", default="H3K27ac_HiChIP_loop_anchor")
    parser.add_argument("--template_bigwig")
    parser.add_argument("--output_bigwig")
    args = parser.parse_args()

    opener = gzip.open if args.bedpe.endswith(".gz") else open
    intervals: dict[str, list[tuple[int, int]]] = {}
    input_loops = 0
    interchrom_loops = 0
    with opener(args.bedpe, "rt") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip().split("\t")
            if len(fields) < 6:
                raise ValueError(f"Expected at least six BEDPE columns: {line!r}")
            for offset in (0, 3):
                chrom = fields[offset]
                start, end = int(fields[offset + 1]), int(fields[offset + 2])
                if end <= start:
                    raise ValueError(f"Invalid interval {chrom}:{start}-{end}")
                intervals.setdefault(chrom, []).append((start, end))
            interchrom_loops += fields[0] != fields[3]
            input_loops += 1

    merged: list[tuple[str, int, int]] = []
    for chrom in sorted(intervals, key=chrom_key):
        chrom_intervals = sorted(intervals[chrom])
        current_start, current_end = chrom_intervals[0]
        for start, end in chrom_intervals[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                merged.append((chrom, current_start, current_end))
                current_start, current_end = start, end
        merged.append((chrom, current_start, current_end))

    output_bed = Path(args.output_bed)
    output_bed.parent.mkdir(parents=True, exist_ok=True)
    output_opener = gzip.open if output_bed.suffix == ".gz" else open
    with output_opener(output_bed, "wt") as handle:
        for chrom, start, end in merged:
            handle.write(f"{chrom}\t{start}\t{end}\t{args.feature_name}\n")
    Path(args.features_file).write_text(f"{args.feature_name}\n")
    if bool(args.template_bigwig) != bool(args.output_bigwig):
        raise ValueError("Provide both --template_bigwig and --output_bigwig")
    if args.output_bigwig:
        with pyBigWig.open(args.template_bigwig) as template:
            chrom_sizes = template.chroms()
        chrom_order = {chrom: index for index, chrom in enumerate(chrom_sizes)}
        bigwig_intervals = sorted(
            (row for row in merged if row[0] in chrom_sizes),
            key=lambda row: (chrom_order[row[0]], row[1]),
        )
        with pyBigWig.open(args.output_bigwig, "w") as bigwig:
            bigwig.addHeader(list(chrom_sizes.items()))
            bigwig.addEntries(
                [row[0] for row in bigwig_intervals],
                [row[1] for row in bigwig_intervals],
                ends=[row[2] for row in bigwig_intervals],
                values=[1.0] * len(bigwig_intervals),
            )
    covered_bp = sum(end - start for _, start, end in merged)
    print(f"input loops: {input_loops}")
    print(f"inter-chromosomal BEDPE rows discarded as pairings: {interchrom_loops}")
    print(f"merged loop-anchor intervals: {len(merged)}")
    print(f"covered bp: {covered_bp}")
    print(f"wrote: {output_bed}")
    print(f"wrote: {args.features_file}")
    if args.output_bigwig:
        print(f"wrote: {args.output_bigwig}")


if __name__ == "__main__":
    main()
