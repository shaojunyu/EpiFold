import grelu
import grelu.data.preprocess
import grelu.sequence.format
import grelu.sequence.utils
import grelu.io.bigwig
import torch
import cooler
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from typing import List, Union, Optional, Tuple
from cooltools.lib.numutils import (
    adaptive_coarsegrain,
    observed_over_expected,
    interp_nan,
)
from .cnv_utils import load_cnv_segments, get_cnv_track


class ChromatinInteractionDataset(Dataset):
    """
    A dataset class for multi-omics data.
    Args:
        intervals: pd.DataFrame
            A DataFrame containing the genomic intervals with columns:
            'chrom', 'start', 'end'.
        # hic, hichip, micro-C or other types of chromatin interaction data
        cool_files: Union[str, List[str]],
            The path to the .mcool/.cool files, multiple files can be specified
            for multi-task learning.
        resolution: int
            The resolution for the Hi-C data if it is a mcool file,
            otherwise this parameter is ignored and
            the default resolution from cool file is used.
        diagonal_offset: int
            The offset for the diagonal, used to ignore the first n diagonals.
        genome: str
            The genome version of the Hi-C data.
        bigwig_files: Union[str, List[str]], optional
            The path to the bigwig files.
        bigwig_transforms: Union[str, List[str]], optional
            The transform to apply to the bigwig signal. Options: 'log', 'sqrt', 'none'.
        target_crop_size: int
            The size to crop the chromatin interaction matrix, 0 means no cropping.
        target_normalization: str
            The normalization method for the Hi-C data. Options: 'log2', 'log_ove', 'ove'.
            - 'log2': log2(balanced + 1)
            - 'log_ove': log(O/E) using local observed/expected
            - 'ove': O/E ratio using local observed/expected
        target_min_clip: float, optional
            Minimum value to clip the target data. If None, no clipping is applied.
        target_max_clip: float, optional
            Maximum value to clip the target data. If None, no clipping is applied.
        rc_augment: bool
            Whether to apply reverse complement augmentation. If True, adds RC copies for all samples.
        max_seq_shift: int
            The maximum shift of the input DNA sequence (in bp). If > 0, enables shift augmentation for all samples.
        n_shifts_per_sample: int
            Number of random shift versions to generate per sample (default: 1).
        seed: int
            The random seed for data augmentation.
        cnv_file: str, optional
            Path to an ASCAT CNV .seg.txt file. If provided, per-base copy number
            is concatenated as an additional input channel.
        cnv_log_transform: bool
            If True, apply log2(CN/2 + 1) transform to normalize CNV values.
            This centers diploid (CN=2) at ~1.0. Default: True.
    """

    def __init__(
        self,
        intervals: pd.DataFrame,
        cool_files: Union[str, List[str]],
        resolution: Optional[int] = None,
        balance: bool = False,
        diagonal_offset: int = 0,
        genome: str = "hg38",
        # optional epigenomic data
        bigwig_files: Optional[Union[str, List[str]]] = None,
        bigwig_transforms: Optional[Union[str, List[str]]] = None,
        # crop
        target_crop_size: int = 0,
        target_normalization: str = "log2",
        target_shape: str = "upper_tri",  # 'matrix' or 'upper_tri', return the full matrix or the upper triangle vector
        target_min_clip: Optional[float] = None,  # minimum value to clip target data
        target_max_clip: Optional[float] = None,  # maximum value to clip target data
        # data augmentation for input DNA sequence
        rc_augment: bool = False,  # reverse complement augmentation (applies to all samples)
        max_seq_shift: int = 0,  # max shift of input DNA seq (in bp), if > 0, enables shift augmentation for all samples
        n_shifts_per_sample: int = 1,  # number of random shift versions per sample
        seed: int = 0,  # random seed for data augmentation
        # CNV data
        cnv_file: Optional[str] = None,  # path to ASCAT CNV .seg.txt file
        cnv_log_transform: bool = True,  # apply log2(CN/2 + 1) transform
    ):
        super().__init__()
        self.intervals = intervals
        self.cool_files = cool_files
        self.resolution = resolution
        self.balance = balance
        self.diagonal_offset = diagonal_offset
        self.genome = genome
        self.bigwig_files = bigwig_files
        self.target_crop_size = target_crop_size
        self.target_shape = target_shape
        self.target_normalization = target_normalization
        self.target_min_clip = target_min_clip
        self.target_max_clip = target_max_clip
        self.rc_augment = rc_augment
        self.max_seq_shift = max_seq_shift
        self.n_shifts_per_sample = n_shifts_per_sample
        self.seed = seed
        self.cnv_file = cnv_file
        self.cnv_log_transform = cnv_log_transform

        # whether in prediction mode
        # if True, the dataset will return only the input sequence
        # without the label (chromatin interaction matrix)
        self.prediction_mode = False

        # determine cool file type
        self.cool = []
        if isinstance(cool_files, str):
            cool_files = [cool_files]
        for cool_file in cool_files:
            if cool_file.endswith(".mcool"):
                # mcool file, use resolution
                if resolution is None:
                    raise ValueError("Resolution must be specified for mcool files.")
                self.cool.append(
                    cooler.Cooler(f"{cool_file}::resolutions/{resolution}")
                )
            else:
                # cool file, use default resolution
                self.cool.append(cooler.Cooler(cool_file))
                self.resolution = int(self.cool[-1].info["bin-size"])

        # Detect chromosome naming convention in cool files
        # Check if chromosomes have "chr" prefix
        cool_chroms = self.cool[0].chroms()[:]["name"].tolist()
        self._cool_has_chr_prefix = any(c.startswith("chr") for c in cool_chroms)

        # Convert bigwig transform strings to functions
        if bigwig_transforms is not None:
            if isinstance(bigwig_transforms, str):
                bigwig_transforms = [bigwig_transforms]

            transform_map = {
                "log": lambda x: np.log(x + 1),
                "sqrt": lambda x: np.sqrt(x),
                "none": lambda x: x,
                None: lambda x: x,
            }

            self.bigwig_transforms = []
            for transform in bigwig_transforms:
                if transform not in transform_map:
                    raise ValueError(
                        f"Unknown transform: {transform}. Options: 'log', 'sqrt', 'none'"
                    )
                self.bigwig_transforms.append(transform_map[transform])
        else:
            self.bigwig_transforms = None

        # Load CNV data if provided
        if cnv_file is not None:
            self.cnv_df = load_cnv_segments(cnv_file)
        else:
            self.cnv_df = None

        # Build augmentation index mapping
        self._build_augmentation_index()

    def _build_augmentation_index(self):
        """
        Build index mapping for data augmentation.
        Augmentation strategy:
        1. First, add RC versions for all samples (if enabled)
        2. Then, add shift versions for all current samples (original + RC if applicable)

        This creates a hierarchical augmentation where shift is applied to both
        original and RC versions.
        """
        n_original = len(self.intervals)
        rng = np.random.RandomState(self.seed)

        # Collect all augmentation samples
        augmentation_records = []

        # Helper function to create augmentation record
        def add_record(data_idx: int, apply_rc: bool, seq_shift: int, aug_type: str):
            interval = self.intervals.iloc[data_idx]
            return {
                "data_idx": data_idx,
                "apply_rc": apply_rc,
                "seq_shift": seq_shift,
                "chrom": interval.chrom,
                "orig_start": interval.start,
                "orig_end": interval.end,
                "aug_type": aug_type,
            }

        # Step 1: Add all original samples (no augmentation)
        for i in range(n_original):
            augmentation_records.append(add_record(i, False, 0, "original"))

        # Step 2: Add RC versions for all samples (if enabled)
        if self.rc_augment:
            for i in range(n_original):
                augmentation_records.append(add_record(i, True, 0, "rc"))

        # Step 3: Add shift versions for all current samples (original + RC)
        # This applies shift to both original and RC versions
        shift_enabled = self.max_seq_shift > 0 and self.n_shifts_per_sample > 0
        if shift_enabled:
            # Build base samples to shift: original + RC (if enabled)
            base_samples = [
                {"data_idx": i, "apply_rc": False} for i in range(n_original)
            ]
            if self.rc_augment:
                base_samples.extend(
                    [{"data_idx": i, "apply_rc": True} for i in range(n_original)]
                )

            # Generate shift candidates for all base samples
            shift_candidates = []
            for base_sample in base_samples:
                data_idx = base_sample["data_idx"]
                apply_rc = base_sample["apply_rc"]

                interval = self.intervals.iloc[data_idx]
                chrom = interval.chrom
                start = interval.start
                end = interval.end

                # Generate n_shifts_per_sample random shifts
                for _ in range(self.n_shifts_per_sample):
                    # Generate non-zero shift
                    shift = 0
                    while shift == 0:
                        shift = rng.randint(-self.max_seq_shift, self.max_seq_shift + 1)

                    seq_start = start + shift
                    seq_end = end + shift

                    shift_candidates.append(
                        {
                            "data_idx": data_idx,
                            "apply_rc": apply_rc,
                            "shift": shift,
                            "chrom": chrom,
                            "orig_start": start,
                            "orig_end": end,
                            "seq_start": seq_start,
                            "seq_end": seq_end,
                        }
                    )

            # Batch validate all shifted coordinates
            if shift_candidates:
                df_test = pd.DataFrame(
                    [
                        {
                            "chrom": c["chrom"],
                            "start": c["seq_start"],
                            "end": c["seq_end"],
                        }
                        for c in shift_candidates
                    ]
                )
                df_filtered = grelu.data.preprocess.filter_chrom_ends(
                    df_test, self.genome
                )

                # Only add samples that passed validation
                valid_indices = set(df_filtered.index)
                for idx, candidate in enumerate(shift_candidates):
                    if idx in valid_indices:
                        aug_type = "rc+shift" if candidate["apply_rc"] else "shift"
                        augmentation_records.append(
                            add_record(
                                candidate["data_idx"],
                                candidate["apply_rc"],
                                candidate["shift"],
                                aug_type,
                            )
                        )

        # Create DataFrame from records
        self.augmentation_map = pd.DataFrame(augmentation_records)
        # de-duplicate augmentation map
        self.augmentation_map = self.augmentation_map.drop_duplicates()

        # Print augmentation summary
        print(f"\nAugmentation Summary:")
        print(f"  Original samples: {len(self.intervals)}")
        print(f"  Total augmented samples: {len(self.augmentation_map)}")
        print(f"  Augmentation breakdown:")
        if len(self.augmentation_map) > 0:
            for aug_type, count in (
                self.augmentation_map["aug_type"].value_counts().items()
            ):
                print(f"    {aug_type}: {count}")
            if self.max_seq_shift > 0 and self.n_shifts_per_sample > 0:
                print(f"  Shifts per sample: {self.n_shifts_per_sample}")
        print()

    def _reverse_complement_target(self, target):
        """
        Apply reverse complement to chromatin interaction target.
        Handles both full matrix and upper triangle vector formats.

        Args:
            target: tensor of shape [n_tasks, N, N] (full matrix) or [n_tasks, vec_len] (upper triangle)
        """
        # Determine if target is full matrix or upper triangle vector
        if target.dim() == 3:
            # Full matrix format: [n_tasks, N, N]
            # Simply flip both spatial dimensions
            return torch.flip(target, dims=[1, 2])

        elif target.dim() == 2:
            # Upper triangle vector format: [n_tasks, vec_len]
            # Need to reconstruct matrix, flip, and extract upper triangle
            return self._reverse_complement_triu(target)

        elif target.dim() == 1:
            # Single task upper triangle vector: [vec_len]
            # Add task dimension, process, then remove
            return self._reverse_complement_triu(target.unsqueeze(0)).squeeze(0)

        else:
            raise ValueError(f"Unexpected target dimensions: {target.shape}")

    def _reverse_complement_triu(self, triu_vector):
        """
        Apply reverse complement to an upper triangle vector.
        Steps:
        1. Convert upper triangle vector to full symmetric matrix
        2. Flip the matrix both vertically and horizontally (RC)
        3. Extract upper triangle back to vector

        Args:
            triu_vector: tensor of shape [n_tasks, vec_len]
        """
        n_tasks, vec_len = triu_vector.shape

        # Infer matrix size from vector length
        n = int(np.sqrt(2 * vec_len + 0.25) - 0.5) + self.diagonal_offset

        # Create empty matrices for all tasks at once [n_tasks, n, n]
        mats = torch.zeros(n_tasks, n, n, dtype=triu_vector.dtype)

        # Fill upper triangles for all tasks
        triu_indices = torch.triu_indices(n, n, offset=self.diagonal_offset)
        mats[:, triu_indices[0], triu_indices[1]] = triu_vector

        # Make symmetric by copying upper to lower (transpose last 2 dims)
        mats = mats + mats.transpose(1, 2)

        # Reverse complement: flip spatial dimensions for all tasks
        mats_rc = torch.flip(mats, dims=[1, 2])

        # Extract upper triangles back for all tasks
        output = mats_rc[:, triu_indices[0], triu_indices[1]]

        return output

    def _convert_chrom_name(self, chrom: str) -> str:
        """Convert chromosome name to match cool file format.

        Args:
            chrom: Chromosome name (e.g., 'chr1' or '1')

        Returns:
            Chromosome name matching the cool file format
        """
        chrom = str(chrom)
        has_chr = chrom.startswith("chr")

        if self._cool_has_chr_prefix and not has_chr:
            # Cool file has chr prefix, but interval doesn't
            return f"chr{chrom}"
        elif not self._cool_has_chr_prefix and has_chr:
            # Cool file doesn't have chr prefix, but interval does
            return chrom[3:]  # Remove "chr" prefix
        else:
            # Already matching
            return chrom

    def fetch_region(self, region: str) -> np.ndarray:
        """Fetch chromatin contact data at a region"""
        dat = []

        for clr in self.cool:
            if self.target_normalization == "log2":
                # Standard log2 normalization
                matrix = np.log2(clr.matrix(balance=self.balance).fetch(region) + 1)

            elif self.target_normalization in ["ove", "log_ove"]:
                # Local O/E normalization (Like Akita-style, Orca-style)
                # balanced = clr.matrix(balance=True).fetch(region)
                # raw = clr.matrix(balance=False).fetch(region)

                # Apply adaptive coarse-graining
                observed = adaptive_coarsegrain(
                    clr.matrix(balance=True).fetch(region),
                    clr.matrix(balance=False).fetch(region),
                )

                # Calculate local observed/expected
                mask = ~np.isnan(observed)
                oe = observed_over_expected(interp_nan(observed), mask)[0]

                if self.target_normalization == "log_ove":
                    # log(O/E)
                    matrix = np.log(oe)
                else:
                    # Raw O/E ratio
                    matrix = oe
            else:
                raise ValueError(
                    f"Unknown target normalization: {self.target_normalization}. "
                    f"Options: 'log2', 'ove', 'log_ove'"
                )

            dat.append(matrix)

        # Apply cropping if specified
        if self.target_crop_size > 0:
            dat = [
                d[
                    self.target_crop_size : -self.target_crop_size,
                    self.target_crop_size : -self.target_crop_size,
                ]
                for d in dat
            ]

        # Convert to upper triangle if specified
        if self.target_shape == "upper_tri":
            # return only the upper triangle of the matrix to a 1D vector
            dat = [d[np.triu_indices(d.shape[0], k=self.diagonal_offset)] for d in dat]

        dat = np.stack(dat)
        return dat

    def __len__(self):
        return len(self.augmentation_map)

    def __getitem__(self, idx):
        # Get augmentation info for this sample from DataFrame
        aug_info = self.augmentation_map.iloc[idx]
        data_idx = aug_info["data_idx"]
        apply_rc = aug_info["apply_rc"]
        seq_shift = aug_info["seq_shift"]

        # Get original interval
        interval = self.intervals.iloc[data_idx]
        chrom = interval.chrom
        start = interval.start
        end = interval.end

        # Apply shift to sequence coordinates (already validated during augmentation index building)
        seq_start = start + seq_shift
        seq_end = end + seq_shift

        # Get sequence with shifted coordinates
        seq = grelu.sequence.format.convert_input_type(
            pd.DataFrame({"chrom": [chrom], "start": [seq_start], "end": [seq_end]}),
            "indices",
            genome=self.genome,
        )

        # Apply reverse complement to sequence if needed
        if apply_rc:
            seq = grelu.sequence.utils.reverse_complement(seq, input_type="indices")

        # One-hot encode
        seq = grelu.sequence.format.indices_to_one_hot(seq)[0]

        # Add bigwig signal if provided (use same shifted coordinates as sequence)
        if self.bigwig_files is not None:
            shifted_interval = pd.DataFrame(
                {"chrom": [chrom], "start": [seq_start], "end": [seq_end]}
            )
            bw_signal = grelu.io.bigwig.read_bigwig(
                shifted_interval, self.bigwig_files, aggfunc=None
            )[0]
            # Apply transforms
            if self.bigwig_transforms is not None:
                for i, transform in enumerate(self.bigwig_transforms):
                    bw_signal[i] = transform(bw_signal[i])
            bw_signal = torch.tensor(bw_signal, dtype=torch.float32)

            # Apply reverse complement to bigwig signal if needed
            if apply_rc:
                bw_signal = torch.flip(bw_signal, dims=[1])

            seq = torch.cat([seq, bw_signal], dim=0)

        # Add CNV track if provided (use same shifted coordinates as sequence)
        if self.cnv_df is not None:
            cnv_track = get_cnv_track(self.cnv_df, chrom, seq_start, seq_end)
            if self.cnv_log_transform:
                cnv_track = np.log2(cnv_track / 2.0 + 1.0)
            cnv_track = torch.tensor(cnv_track, dtype=torch.float32).unsqueeze(
                0
            )  # (1, L)

            # Apply reverse complement to CNV track if needed
            if apply_rc:
                cnv_track = torch.flip(cnv_track, dims=[1])

            seq = torch.cat([seq, cnv_track], dim=0)

        # Fetch target using original (non-shifted) region
        # Convert chromosome name to match cool file format
        cool_chrom = self._convert_chrom_name(chrom)
        region = "{}:{}-{}".format(cool_chrom, start, end)
        label = self.fetch_region(region)
        label = torch.tensor(label, dtype=torch.float32)

        # Apply reverse complement to target if needed
        if apply_rc:
            label = self._reverse_complement_target(label)

        # Target clipping
        if self.target_max_clip is not None:
            label = torch.clamp(label, max=self.target_max_clip)
        if self.target_min_clip is not None:
            label = torch.clamp(label, min=self.target_min_clip)

        if self.prediction_mode:
            return seq

        return seq, label


class AkitaDataset(Dataset):
    """
    A dataset class for Akita data.
    The dataset loads preprocessed numpy files by Akita pipeline for inputs and targets.

    Args:
        input_numpy_file: Path to input numpy file
        target_numpy_file: Path to target numpy file
        cell_type: Optional cell type identifier
        rc_augment: If True, augment training set by adding reverse complement copies
        rc_augment_ratio: Ratio of samples to augment with RC (default: 0.1 for 10%)
        rc_augment_seed: Random seed for selecting which samples to augment
        diagonal_offset: Diagonal offset for upper triangle (default: 2)
    """

    def __init__(
        self,
        input_numpy_file: str,
        target_numpy_file: str,
        cell_type: Optional[str] = None,
        rc_augment: bool = False,
        rc_augment_ratio: float = 0.1,
        rc_augment_seed: int = 42,
        diagonal_offset: int = 2,
    ) -> None:
        super().__init__()
        self.input_numpy_file = input_numpy_file
        self.target_numpy_file = target_numpy_file
        self.cell_type = cell_type
        self.rc_augment = rc_augment
        self.rc_augment_ratio = rc_augment_ratio
        self.diagonal_offset = diagonal_offset
        self.inputs = np.load(self.input_numpy_file, mmap_mode="r")
        self.targets = np.load(self.target_numpy_file, mmap_mode="r")

        self.prediction_mode = False

        # Build index mapping for RC augmentation
        # If rc_augment=True, expand dataset by adding RC copies of selected samples
        if self.rc_augment:
            n_original = self.inputs.shape[0]
            n_rc = int(n_original * rc_augment_ratio)

            # Randomly select which samples to augment with RC
            rng = np.random.RandomState(rc_augment_seed)
            self.rc_indices = rng.choice(n_original, size=n_rc, replace=False)

            # Create index mapping:
            # indices [0, n_original) -> original samples
            # indices [n_original, n_original+n_rc) -> RC augmented samples
            self.index_map = []
            self.is_rc = []

            # Add all original samples
            for i in range(n_original):
                self.index_map.append(i)
                self.is_rc.append(False)

            # Add RC augmented samples
            for i in self.rc_indices:
                self.index_map.append(i)
                self.is_rc.append(True)
        else:
            # No augmentation, use original indices
            n_original = self.inputs.shape[0]
            self.index_map = list(range(n_original))
            self.is_rc = [False] * n_original

    def _reverse_complement_triu(self, triu_vector):
        """
        Apply reverse complement to an upper triangle vector.
        Steps:
        1. Convert upper triangle vector to full symmetric matrix
        2. Flip the matrix both vertically and horizontally (RC)
        3. Extract upper triangle back to vector

        Args:
            triu_vector: tensor of shape [n_tasks, vec_len] or [vec_len]
        """
        # Handle both single task and multi-task cases
        if triu_vector.dim() == 1:
            triu_vector = triu_vector.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        n_tasks, vec_len = triu_vector.shape

        # Infer matrix size from vector length
        n = int(np.sqrt(2 * vec_len + 0.25) - 0.5) + self.diagonal_offset

        # Create empty matrices for all tasks at once [n_tasks, n, n]
        mats = torch.zeros(n_tasks, n, n, dtype=triu_vector.dtype)

        # Fill upper triangles for all tasks
        triu_indices = torch.triu_indices(n, n, offset=self.diagonal_offset)
        mats[:, triu_indices[0], triu_indices[1]] = triu_vector

        # Make symmetric by copying upper to lower (transpose last 2 dims)
        mats = mats + mats.transpose(1, 2)

        # Reverse complement: flip spatial dimensions for all tasks
        mats_rc = torch.flip(mats, dims=[1, 2])

        # Extract upper triangles back for all tasks
        output = mats_rc[:, triu_indices[0], triu_indices[1]]

        if squeeze_output:
            output = output.squeeze(0)

        return output

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(
        self, idx: int
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Get the actual data index and whether to apply RC
        data_idx = self.index_map[idx]
        apply_rc = self.is_rc[idx]

        input_seq = torch.tensor(self.inputs[data_idx], dtype=torch.float32)
        # input_seq shape: (L, 4), need to transpose to (4, L)
        input_seq = input_seq.permute(1, 0)

        # Apply reverse complement if this is an RC augmented sample
        if apply_rc:
            # Reverse complement: flip both dimensions
            # (4, L) -> reverse bases (flip dim 0: A<->T, C<->G) and reverse sequence (flip dim 1)
            input_seq = torch.flip(input_seq, dims=[0, 1])

        if self.prediction_mode:
            return input_seq

        target = torch.tensor(self.targets[data_idx], dtype=torch.float32)
        target = target.permute(1, 0)

        # Apply RC transformation to target if needed
        if apply_rc:
            # Reverse complement the Hi-C contact matrix (upper triangle vector)
            target = self._reverse_complement_triu(target)

        return input_seq, target
