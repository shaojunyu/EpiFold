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
from typing import List, Union, Optional

from epifold.data.normalization import normalize_log2, normalize_akita, normalize_orca
from .cnv_utils import load_cnv_segments, get_cnv_track


class ChromatinInteractionDataset(Dataset):
    """
    A dataset class for chromatin interaction data (Hi-C, HiChIP, Micro-C, etc.)
    with optional epigenomic signal (bigwig) inputs.

    Supports three target normalization presets:
    - 'log2': Simple log2(balanced + 1). Suitable for general use.
    - 'akita': Akita-style local observed/expected normalization.
        Uses adaptive coarse-graining, local O/E, log transform, and clipping.
        (Fudenberg et al., Nature Methods 2020)
    - 'orca': Orca-style global observed/expected normalization.
        Uses adaptive coarse-graining with pre-computed expected values.
        Requires ``orca_expected_npy`` to be specified.
        (Zhou, Nature Genetics 2022)

    Args:
        intervals: pd.DataFrame
            A DataFrame containing the genomic intervals with columns:
            'chrom', 'start', 'end'.
        cool_files: Union[str, List[str]]
            Path to the .mcool/.cool files. Multiple files can be specified
            for multi-task learning.
        resolution: int, optional
            Resolution for Hi-C data (required for .mcool files).
            For .cool files, the resolution is read from file metadata.
        balance: bool
            Whether to use ICE-balanced matrix. Only used by 'log2' normalization.
            'akita' and 'orca' presets always use balanced matrices internally.
        diagonal_offset: int
            Number of near-diagonal diagonals to exclude. Used for upper
            triangle extraction and Akita-style diagonal clipping.
        genome: str
            Genome assembly version (default: 'hg38').
        bigwig_files: Union[str, List[str]], optional
            Path to bigwig files for epigenomic signal input.
        bigwig_transforms: Union[str, List[str]], optional
            Transform to apply to bigwig signal. Options: 'log', 'sqrt', 'none'.
        target_crop_size: int
            Number of bins to crop from each side of the matrix (default: 0).
        target_normalization: str
            Normalization method. Options: 'log2', 'akita', 'orca'.
        target_shape: str
            Output shape. 'upper_tri' for upper triangle vector,
            'matrix' for full matrix (default: 'upper_tri').
        target_min_clip: float, optional
            Minimum value to clip the target.
        target_max_clip: float, optional
            Maximum value to clip the target.
        akita_clip: float
            Symmetric clip value for Akita log(O/E) (default: 2).
            Only used when target_normalization='akita'.
        orca_expected_npy: Union[str, List[str]], optional
            Path to pre-computed expected values (.npy) for Orca normalization.
            Required when target_normalization='orca'.
            If a single string is provided, it is used for all cool files.
            If a list, must match the number of cool_files.
        orca_downsample_to: int, optional
            Target matrix dimension for Orca downsampling.
            Only used when target_normalization='orca'.
        rc_augment: bool
            Whether to add reverse complement augmented copies (default: False).
        max_seq_shift: int
            Maximum shift of input DNA sequence in bp. If > 0, enables
            shift augmentation (default: 0).
        n_shifts_per_sample: int
            Number of random shift versions per sample (default: 1).
        seed: int
            Random seed for data augmentation (default: 0).
        cnv_file: str, optional
            Path to an ASCAT CNV .seg.txt file. If provided, per-base copy number
            is concatenated as an additional input channel.
        cnv_log_transform: bool
            If True, apply log2(CN/2 + 1) transform to normalize CNV values.
            This centers diploid (CN=2) at ~1.0. Default: True.
    """

    VALID_NORMALIZATIONS = ("log2", "akita", "orca")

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
        # target processing
        target_crop_size: int = 0,
        target_normalization: str = "log2",
        target_shape: str = "upper_tri",
        target_min_clip: Optional[float] = None,
        target_max_clip: Optional[float] = None,
        # akita-specific parameters
        akita_clip: float = 2.0,
        # orca-specific parameters
        orca_expected_npy: Optional[Union[str, List[str]]] = None,
        orca_downsample_to: Optional[int] = None,
        # data augmentation for input DNA sequence
        rc_augment: bool = False,
        max_seq_shift: int = 0,
        n_shifts_per_sample: int = 1,
        seed: int = 0,
        # CNV data
        cnv_file: Optional[str] = None,
        cnv_log_transform: bool = True,
    ):
        super().__init__()

        if target_normalization not in self.VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unknown target_normalization: '{target_normalization}'. "
                f"Options: {self.VALID_NORMALIZATIONS}"
            )
        if target_normalization == "orca" and orca_expected_npy is None:
            raise ValueError(
                "orca_expected_npy must be specified when target_normalization='orca'"
            )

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
        self.akita_clip = akita_clip
        self.orca_expected_npy = orca_expected_npy
        self.orca_downsample_to = orca_downsample_to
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
                if resolution is None:
                    raise ValueError("Resolution must be specified for mcool files.")
                self.cool.append(
                    cooler.Cooler(f"{cool_file}::resolutions/{resolution}")
                )
            else:
                self.cool.append(cooler.Cooler(cool_file))
                self.resolution = int(self.cool[-1].info["bin-size"])

        # Normalize orca_expected_npy to a list matching cool files
        if self.orca_expected_npy is not None:
            if isinstance(self.orca_expected_npy, str):
                self.orca_expected_npy = [self.orca_expected_npy] * len(self.cool)
            if len(self.orca_expected_npy) != len(self.cool):
                raise ValueError(
                    f"orca_expected_npy length ({len(self.orca_expected_npy)}) "
                    f"must match cool_files length ({len(self.cool)})"
                )

        # Detect chromosome naming convention in cool files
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
        print("\nAugmentation Summary:")
        print(f"  Original samples: {len(self.intervals)}")
        print(f"  Total augmented samples: {len(self.augmentation_map)}")
        print("  Augmentation breakdown:")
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
        """
        Fetch and normalize chromatin contact data for a region.

        Applies the normalization method specified by ``target_normalization``:
        - 'log2': log2(balanced + 1)
        - 'akita': local O/E with adaptive coarse-graining and clipping
        - 'orca': global O/E with pre-computed expected values

        Args:
            region: Genomic region string, e.g. 'chr1:0-1000000'.

        Returns:
            np.ndarray of shape [n_tasks, ...] where the spatial dimensions
            depend on ``target_shape`` ('matrix' or 'upper_tri').
        """
        dat = []

        for i, clr in enumerate(self.cool):
            if self.target_normalization == "log2":
                matrix = normalize_log2(clr, region, balance=self.balance)

            elif self.target_normalization == "akita":
                matrix = normalize_akita(
                    clr,
                    region,
                    diagonal_offset=self.diagonal_offset,
                    clip=self.akita_clip,
                )

            elif self.target_normalization == "orca":
                matrix = normalize_orca(
                    clr,
                    region,
                    expected_npy=self.orca_expected_npy[i],
                    downsample_to=self.orca_downsample_to,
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
