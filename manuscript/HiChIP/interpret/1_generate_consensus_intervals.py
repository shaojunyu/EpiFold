import pandas as pd
import numpy as np
from pathlib import Path

def main():
    root = Path(__file__).resolve().parents[3]
    processed_dir = root / "manuscript" / "data" / "processed"
    out_dir = root / "manuscript" / "results" / "HiChIP_interpret" / "consensus"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all intervals.csv files
    interval_files = list(processed_dir.glob("*/intervals.csv"))
    print(f"Found {len(interval_files)} interval files.")
    
    if not interval_files:
        print("No interval files found. Exiting.")
        return
        
    # Intersect all files: extract chrom, start, end as tuples and compute intersection
    all_intervals = []
    for f in interval_files:
        df = pd.read_csv(f)
        if 'chrom' in df.columns and 'start' in df.columns and 'end' in df.columns:
            # Convert to list of tuples for set intersection
            regions = list(zip(df['chrom'], df['start'], df['end']))
            all_intervals.append(set(regions))
            
    # Compute intersection of all sets
    consensus_set = set.intersection(*all_intervals)
    
    # Convert back to DataFrame
    consensus_df = pd.DataFrame(list(consensus_set), columns=['chrom', 'start', 'end'])
    
    # Sort by genomic coordinates for convenience
    # Extract chromosome number for correct sorting (chr1, chr2, ..., chr10, chr11, chrX, chrY)
    def chrom_sort_key(chrom):
        if chrom.startswith('chr'):
            num_part = chrom[3:]
            if num_part.isdigit():
                return (0, int(num_part))
            elif num_part == 'X':
                return (1, 0)
            elif num_part == 'Y':
                return (2, 0)
            else:
                return (3, num_part)
        return (4, chrom)

    consensus_df['sort_key'] = consensus_df['chrom'].apply(chrom_sort_key)
    consensus_df = consensus_df.sort_values(by=['sort_key', 'start']).drop(columns=['sort_key']).reset_index(drop=True)
    
    # Add a default diag_NA_rate (some datasets require this field)
    consensus_df['diag_NA_rate'] = 0.0
    
    out_path = out_dir / "consensus_whole_genome_2Mb_5kb.csv"
    consensus_df.to_csv(out_path, index=False)
    
    print(f"Generated consensus intervals with {len(consensus_df)} regions.")
    print(f"Saved to: {out_path}")
    
    # Print the number of regions per chromosome
    print("\nRegions per chromosome:")
    print(consensus_df['chrom'].value_counts().sort_index())

if __name__ == "__main__":
    main()
