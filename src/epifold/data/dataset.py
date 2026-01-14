import grelu
import torch
import cooler
import grelu.sequence.format
import grelu.io.bigwig
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from typing import List, Union, Optional, Tuple

from .augment import get_multipliers, split_idx
from cooltools.lib.numutils import (
    observed_over_expected,
    adaptive_coarsegrain,
    set_diag,
    interp_nan,
)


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
        bigwig_transform: Union[str, List[str]], optional
            The transform to apply to the bigwig signal.
        bigwig_signal_max_clip: Union[float, List[float]], optional
            The maximum value to clip the bigwig signal.
        target_crop_size: int
            The size to crop the chromatin interaction matrix, 0 means no cropping.
        target_normalization: str
            The normalization method for the Hi-C data, can be 'log2' or 'ove' (observed over expected).
        rc: bool
            Whether to apply reverse complement augmentation to the input DNA sequence.
        max_seq_shift: int
            The maximum shift of the input DNA sequence, used for data augmentation.
        seed: int
            The random seed for data augmentation.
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
        bigwig_signal_max_clip: Optional[Union[float, List[float]]] = None,
        # crop
        target_crop_size: int = 0,
        target_normalization: str = "log2",  # log2 or ove (observed over expected)
        target_shape: str = "upper_tri",  # full or upper_tri, return the full matrix or the upper triangle of the matrix
        # data augmentation for input DNA sequence
        rc: bool = False,  # reverse complement
        max_seq_shift: int = 0,  # max shift of input DNA seq
        seed: int = 0,  # random seed for data augmentation
    ):
        super().__init__()
        self.intervals = intervals
        self.cool_files = cool_files
        self.resolution = resolution
        self.balance = balance
        self.diagonal_offset = diagonal_offset
        self.genome = genome
        self.bigwig_files = bigwig_files
        self.bigwig_signal_max_clip = bigwig_signal_max_clip
        self.target_crop_size = target_crop_size
        self.target_shape = target_shape
        self.target_normalization = target_normalization
        self.rc = rc
        self.max_seq_shift = max_seq_shift
        self.seed = seed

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

        # transform functions, from str to numpy function
        # Convert bigwig transform strings to functions
        if bigwig_transforms is not None:
            if isinstance(bigwig_transforms, str):
                bigwig_transforms = [bigwig_transforms]

            self.bigwig_transforms = []
            for transform in bigwig_transforms:
                if transform == "log":
                    self.bigwig_transforms.append(lambda x: np.log(x + 1))
                elif transform == "sqrt":
                    self.bigwig_transforms.append(lambda x: np.sqrt(x))
                elif transform == "none" or transform is None:
                    self.bigwig_transforms.append(lambda x: x)
                else:
                    raise ValueError(f"Unknown transform: {transform}")
        else:
            self.bigwig_transforms = None

        self.augment(rc, max_seq_shift, seed)

    def fetch_region(self, region: str) -> np.ndarray:
        """Fetch chromatin contact data at a region"""
        if self.target_normalization == "log2":
            dat = [
                np.log2(clr.matrix(balance=self.balance).fetch(region) + 1)
                for clr in self.cool
            ]
            if self.target_crop_size > 0:
                dat = [
                    d[
                        self.target_crop_size : -self.target_crop_size,
                        self.target_crop_size : -self.target_crop_size,
                    ]
                    for d in dat
                ]
            if self.target_shape == "upper_tri":
                # return only the upper triangle of the matrix to a 1D vector
                dat = [
                    d[np.triu_indices(d.shape[0], k=self.diagonal_offset)] for d in dat
                ]
            dat = np.stack(dat)

        elif self.target_normalization == "ove":
            dat = []
            for clr in self.cool:
                mat = clr.matrix(balance=True).fetch(region)

                mat_nan = np.isnan(mat)
                # clip the diagonal values to the median of the diagonal
                clipval = np.nanmedian(np.diag(mat, self.diagonal_offset))
                for i in range(-self.diagonal_offset + 1, self.diagonal_offset):
                    set_diag(mat, clipval, i)
                mat[mat_nan] = np.nan

                smoothed = adaptive_coarsegrain(
                    mat,
                    clr.matrix(balance=False).fetch(region),
                    cutoff=2,
                    max_levels=8,
                )

                ove = observed_over_expected(smoothed, ~np.isnan(smoothed))[0]

                clip = 2
                ove = np.log(ove)
                ove = np.clip(ove, -clip, clip)
                ove = interp_nan(ove)
                for i in range(-self.diagonal_offset + 1, self.diagonal_offset):
                    set_diag(ove, 0, i)

                # crop transformer output
                if self.target_crop_size > 0:
                    ove = ove[
                        self.target_crop_size : -self.target_crop_size,
                        self.target_crop_size : -self.target_crop_size,
                    ]
                if self.target_shape == "upper_tri":
                    # return only the upper triangle of the matrix to a 1D vector
                    ove = ove[np.triu_indices(ove.shape[0], k=self.diagonal_offset)]

                dat.append(ove)
            dat = np.stack(dat)
            # mat = self.cool.matrix(balance=True).fetch(region)

            # # clip the diagonal values to the median of the diagonal
            # clipval = np.nanmedian(np.diag(mat, self.ignore_n_diags))
            # for i in range(-self.ignore_n_diags + 1, self.ignore_n_diags):
            #     set_diag(mat, clipval, i)
            # mat = np.clip(mat, 0, clipval)

            # smoothed = adaptive_coarsegrain(
            #     mat,
            #     self.cool.matrix(balance=False).fetch(region),
            #     cutoff=2,
            #     max_levels=8,
            # )
            # ove = observed_over_expected(smoothed, ~np.isnan(smoothed))[0]
            # ove = np.log(ove)
            # clip = 2
            # ove = np.clip(ove, -clip, clip)
            # ove = interp_nan(ove)
            # for i in range(-self.ignore_n_diags + 1, self.ignore_n_diags):
            #     set_diag(ove, 0, i)
            # return ove
        else:
            raise ValueError(
                f"Unknown target normalization: {self.target_normalization}"
            )

        return dat

    def __len__(self):
        return len(self.intervals)

    def augment(self, rc: bool, max_seq_shift: int, seed: int):
        """generate augmentation config"""
        multipliers = get_multipliers(rc, max_seq_shift)
        # set seed
        np.random.seed(seed)
        augmentation = []
        for i in range(len(self.intervals)):
            chrom, start, end = self.intervals.iloc[i].values[0:3]
            # 随机选择一个multiplier
            aug_idx = np.random.randint(np.prod(multipliers))
            aug_config = split_idx(aug_idx, multipliers)
            # aug_config is a list of 2 int, [rc, seq_shift]
            rc, seq_shift = aug_config
            # 将范围从[0, max_seq_shift]转换为[-max_shift, max_shift]
            seq_shift = seq_shift - max_seq_shift

            new_start = start + seq_shift
            new_end = end + seq_shift
            # df = pd.DataFrame({"chrom": [chrom], "start": [new_start], "end": [new_end]})
            # df = grelu.data.preprocess.filter_chrom_ends(df, self.genome)
            # if len(df) == 0:
            #     new_start = start
            #     new_end = end
            if new_start < 0:
                new_start = start
                new_end = end
            augmentation.append([rc, seq_shift, new_start, new_end])

        self.augmentation = pd.DataFrame(
            augmentation, columns=["rc", "seq_shift", "new_start", "new_end"]
        )

    def __getitem__(self, idx):
        # seq is a pandas DataFrame with columns: chrom, start, end
        # only one row
        interval = self.intervals.iloc[[idx]]
        chrom = interval.chrom.values[0]
        start = interval.start.values[0]
        end = interval.end.values[0]
        region = "{}:{}-{}".format(chrom, start, end)

        # augmentation config
        aug = self.augmentation.iloc[idx]
        rc = aug.rc
        new_start = aug.new_start
        new_end = aug.new_end

        # print(region, rc)
        seq = grelu.sequence.format.convert_input_type(
            pd.DataFrame({"chrom": [chrom], "start": [new_start], "end": [new_end]}),
            "indices",
            genome=self.genome,
        )
        # apply reverse complement
        if rc:
            seq = grelu.sequence.utils.reverse_complement(seq, input_type="indices")

        # One-hot encode
        seq = grelu.sequence.format.indices_to_one_hot(seq)[0]

        # label uses old regions
        label = self.fetch_region(region)

        if self.bigwig_files is not None:
            bw_signal = grelu.io.bigwig.read_bigwig(
                interval, self.bigwig_files, aggfunc=None
            )[0]
            # apply transform
            if self.bigwig_transforms is not None:
                for i, transform in enumerate(self.bigwig_transforms):
                    bw_signal[i] = transform(bw_signal[i])
            # bw_signal is a numpy array of shape (n_bigwig, seq_length)
            # TODO: bigwig_signal clip & normalization
            # if self.bigwig_signal_max_clip is not None:
            #     bw_signal = np.clip(
            #         bw_signal, a_min=None, a_max=self.bigwig_signal_max_clip
            #     )
            bw_signal = torch.tensor(bw_signal, dtype=torch.float32)
            seq = torch.cat([seq, bw_signal], dim=0)

        if self.prediction_mode:
            return seq

        return seq, torch.tensor(label, dtype=torch.float32)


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
