from typing import List

# Helper function: Calculate augmentation multipliers
def get_multipliers(rc: bool, max_seq_shift: int) -> List[int]:
    """Calculate the number of output sequences produced by each augmentation method"""
    multipliers = []
    if rc:
        multipliers.append(2)  # Original sequence and reverse complement sequence
    else:
        multipliers.append(1)  # Only original sequence
        
    if max_seq_shift > 0:
        multipliers.append(2 * max_seq_shift + 1)  # Shift range: -max_shift to +max_shift
    else:
        multipliers.append(1)  # No shifting
        
    return multipliers

# Helper function: Split index
def split_idx(idx: int, multipliers: List[int]) -> List[int]:
    """Split an integer index into multiple indices, each corresponding to one augmentation method"""
    if len(multipliers) == 1:
        return [idx % multipliers[0]]
    
    product = multipliers[1]
    rc_idx = idx // product
    shift_idx = idx % product
    
    return [rc_idx, shift_idx]