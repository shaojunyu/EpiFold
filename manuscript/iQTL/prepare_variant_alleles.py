#!/usr/bin/env python3
"""Annotate loop-QTL rsIDs with biallelic GRCh38 REF/ALT alleles from dbSNP."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd


NCBI_REFSNP_URL = "https://api.ncbi.nlm.nih.gov/variation/v0/refsnp/{rsid}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qtl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fdr", type=float, default=0.1)
    parser.add_argument("--chroms", default="chr11,chr12")
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument("--retries", type=int, default=4)
    return parser.parse_args()


def fetch_refsnp(rsid: str, retries: int) -> dict:
    url = NCBI_REFSNP_URL.format(rsid=rsid.removeprefix("rs"))
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "EpiFold-iQTL/1.0"},
    )
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)
        except (urllib.error.URLError, TimeoutError):
            if attempt + 1 == retries:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def chromosome_from_accession(seq_id: str) -> str | None:
    if not seq_id.startswith("NC_"):
        return None
    number = int(seq_id.split(".")[0].split("_")[1])
    if 1 <= number <= 22:
        return f"chr{number}"
    if number == 23:
        return "chrX"
    if number == 24:
        return "chrY"
    return None


def extract_grch38_snv(record: dict, expected_chrom: str, expected_pos: int) -> dict:
    snapshot = record["primary_snapshot_data"]
    placements = snapshot["placements_with_allele"]
    candidates = []
    for placement in placements:
        annot = placement.get("placement_annot", {})
        if not placement.get("is_ptlp") or annot.get("seq_type") != "refseq_chromosome":
            continue
        chrom = chromosome_from_accession(placement["seq_id"])
        if chrom != expected_chrom:
            continue
        alleles = [x["allele"]["spdi"] for x in placement["alleles"]]
        ref_entries = [
            x for x in alleles if x["deleted_sequence"] == x["inserted_sequence"]
        ]
        alt_entries = [
            x for x in alleles if x["deleted_sequence"] != x["inserted_sequence"]
        ]
        if len(ref_entries) != 1:
            continue
        ref = ref_entries[0]["deleted_sequence"].upper()
        alts = sorted({x["inserted_sequence"].upper() for x in alt_entries})
        pos = int(ref_entries[0]["position"]) + 1
        candidates.append((placement["seq_id"], pos, ref, alts))

    if not candidates:
        return {"status": "no_grch38_primary_placement"}
    seq_id, pos, ref, alts = candidates[0]
    frequency_by_alt = {alt: 0.0 for alt in alts}
    for annotation in snapshot.get("allele_annotations", []):
        for frequency in annotation.get("frequency", []):
            if frequency.get("study_name") not in {"1000Genomes", "1000Genomes_30X"}:
                continue
            observation = frequency.get("observation", {})
            alt = str(observation.get("inserted_sequence", "")).upper()
            if alt not in frequency_by_alt or int(frequency.get("total_count", 0)) == 0:
                continue
            value = int(frequency["allele_count"]) / int(frequency["total_count"])
            frequency_by_alt[alt] = max(frequency_by_alt[alt], value)

    observed_alts = [alt for alt in alts if frequency_by_alt.get(alt, 0) > 0]
    if len(observed_alts) == 1:
        selected_alt = observed_alts[0]
        selection = "1000Genomes_nonzero"
    elif len(alts) == 1:
        selected_alt = alts[0]
        selection = "sole_dbsnp_alt"
    else:
        selected_alt = ""
        selection = "ambiguous"

    status = "ok"
    if pos != expected_pos:
        status = "position_mismatch"
    elif len(ref) != 1 or len(selected_alt) != 1:
        status = "not_biallelic_snv"
    return {
        "dbsnp_seq_id": seq_id,
        "dbsnp_pos": pos,
        "ref": ref,
        "alt": selected_alt,
        "alt_selection": selection,
        "alt_1000g_frequency": frequency_by_alt.get(selected_alt),
        "status": status,
    }


def parse_coordinate_id(var_id: str, expected_chrom: str, expected_pos: int) -> dict | None:
    match = re.fullmatch(r"(?:chr)?([^:]+):(\d+):([ACGT]):([ACGT])", var_id)
    if match is None:
        return None
    chrom, pos, ref, alt = match.groups()
    chrom = f"chr{chrom}"
    pos = int(pos)
    return {
        "dbsnp_seq_id": "coordinate_id",
        "dbsnp_pos": pos,
        "ref": ref,
        "alt": alt,
        "alt_selection": "encoded_in_variant_id",
        "alt_1000g_frequency": None,
        "status": "ok" if (chrom, pos) == (expected_chrom, expected_pos) else "position_mismatch",
    }


def main() -> None:
    args = parse_args()
    chroms = {x.strip() for x in args.chroms.split(",") if x.strip()}
    qtl = pd.read_csv(args.qtl, sep=r"\s+")
    selected = qtl[(qtl["FDR"] < args.fdr) & qtl["var_chr"].isin(chroms)]
    variants = (
        selected[["var_id", "var_chr", "var_from"]]
        .drop_duplicates()
        .sort_values(["var_chr", "var_from"])
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if output.exists():
        old = pd.read_csv(output, sep="\t")
        existing = {row.var_id: row._asdict() for row in old.itertuples(index=False)}

    rows = []
    for i, row in enumerate(variants.itertuples(index=False), start=1):
        if row.var_id in existing and existing[row.var_id].get("status") == "ok":
            result = existing[row.var_id]
        else:
            annotation = parse_coordinate_id(row.var_id, row.var_chr, int(row.var_from))
            if annotation is None:
                try:
                    record = fetch_refsnp(row.var_id, args.retries)
                    annotation = extract_grch38_snv(record, row.var_chr, int(row.var_from))
                except Exception as exc:  # retain failures in the audit table
                    annotation = {"status": f"request_error:{type(exc).__name__}"}
            result = {
                "var_id": row.var_id,
                "var_chr": row.var_chr,
                "qtl_pos": int(row.var_from),
                **annotation,
            }
            time.sleep(args.delay)
        rows.append(result)
        print(f"[{i}/{len(variants)}] {row.var_id}: {result.get('status')}", flush=True)

    columns = [
        "var_id", "var_chr", "qtl_pos", "dbsnp_seq_id", "dbsnp_pos",
        "ref", "alt", "alt_selection", "alt_1000g_frequency", "status",
    ]
    pd.DataFrame(rows).reindex(columns=columns).to_csv(output, sep="\t", index=False)
    print(f"Wrote {len(rows)} variants to {output}")


if __name__ == "__main__":
    main()
