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
