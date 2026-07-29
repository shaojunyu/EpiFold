from cooltools.lib.numutils import set_diag
import numpy as np

HG38_CHROM_SIZES = {
    "chr1": 248956422,
    "chr2": 242193529,
    "chr3": 198295559,
    "chr4": 190214555,
    "chr5": 181538259,
    "chr6": 170805979,
    "chr7": 159345973,
    "chr8": 145138636,
    "chr9": 138394717,
    "chr10": 133797422,
    "chr11": 135086622,
    "chr12": 133275309,
    "chr13": 114364328,
    "chr14": 107043718,
    "chr15": 101991189,
    "chr16": 90338345,
    "chr17": 83257441,
    "chr18": 80373285,
    "chr19": 58617616,
    "chr20": 64444167,
    "chr21": 46709983,
    "chr22": 50818468,
    "chrX": 156040895,
    "chrY": 57227415,
}

# Chromosome index table for inter-chrom model embeddings.
# Derived deterministically from HG38_CHROM_SIZES key order.
HG38_CHROM_LIST = list(HG38_CHROM_SIZES.keys())  # ['chr1', ..., 'chrY']
CHROM_TO_IDX = {c: i for i, c in enumerate(HG38_CHROM_LIST)}
N_HG38_CHROM = len(HG38_CHROM_LIST)  # 24


def five_fold_config(fold: str, genome: str = "hg38") -> dict:
    """
    cross-validation fold configuration for 5-fold cross-validation.
    Args:
        fold: str
            The fold name.
    Returns:
        config: dict
            The configuration for the fold.
    """
    if genome != "hg38":
        raise ValueError("Only hg38 is supported for now.")
    config = {
        "fold0": {
            "val_chroms": ["chr10"],
            "test_chroms": ["chr11", "chr12"],
        },
        "fold1": {
            "val_chroms": ["chr20", "chr21", "chr22"],
            "test_chroms": ["chr1"],
        },
        "fold2": {
            "val_chroms": ["chr17", "chr18"],
            "test_chroms": ["chr6", "chr8"],
        },
        "fold3": {
            "val_chroms": ["chr15", "chr16"],
            "test_chroms": ["chr3", "chr14"],
        },
        "fold4": {
            "val_chroms": ["chr7"],
            "test_chroms": ["chr4", "chr5"],
        },
    }
    return config[fold]


def upper_triu2mat(
    vector_repr: np.ndarray, matrix_len: int, num_diags: int
) -> np.ndarray:
    """Convert upper triangular vector representation to symmetric matrix.
    Args:
        vector_repr: np.ndarray
            1D array containing the upper triangular values of the matrix.
        matrix_len: int
            The size of the output square matrix (number of rows/columns).
        num_diags: int
            The number of diagonals above the main diagonal included in the vector representation.
    Returns:
        np.ndarray
            A symmetric matrix reconstructed from the upper triangular vector representation.
    """
    z = np.zeros((matrix_len, matrix_len))
    triu_tup = np.triu_indices(matrix_len, num_diags)
    z[triu_tup] = vector_repr
    for i in range(-num_diags + 1, num_diags):
        set_diag(z, np.nan, i)
    return z + z.T
