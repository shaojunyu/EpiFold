import grelu
import torch
import cooler
import grelu.sequence.format
import grelu.io.bigwig
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
from typing import List, Union, Optional
from .augment import get_multipliers, split_idx
from cooltools.lib.numutils import (
    observed_over_expected,
    adaptive_coarsegrain,
    set_diag,
    interp_nan
)


# TODO: hic data normalization
class ChromatinInteractionDataset(Dataset):
    """
    A dataset class for multi-omics data.
    Args:
        cool_file: str
            The path to the mcool file or cool file.
        resolution: int
            The resolution for the Hi-C data if it is a mcool file,
            otherwise this parameter is ignored and
            the default resolution from cool file is used.
        genome: str
            The genome version of the Hi-C data.
        bigwig_files: Union[str, List[str]], optional
            The path to the bigwig files.
        bigwig_transform: Union[str, List[str]], optional
            The transform to apply to the bigwig signal.
        bigwig_signal_max_clip: Union[float, List[float]], optional
            The maximum value to clip the bigwig signal.
    """

    def __init__(
        self,
        intervals: pd.DataFrame,
        # hic or hichip data
        cool_file: str,
        resolution: int,
        balance: bool = False,
        # ignore the first n diagonals
        ignore_n_diags: int = 0,
        # genome information
        genome: str = "hg38",
        # optional epigenomic data
        bigwig_files: Optional[Union[str, List[str]]] = None,
        bigwig_transforms: Optional[Union[str, List[str]]] = None,
        bigwig_signal_max_clip: Optional[Union[float, List[float]]] = None,
        # crop
        target_crop_size: int = 0,
        # target data preprocessing
        target_normalization: str = "log2",  # log2 or ove (observed over expected)
        # data augmentation
        rc: bool = False,  # reverse complement
        max_seq_shift: int = 0,  # max shift of input DNA seq
        seed: int = 0,  # random seed for data augmentation
    ):
        super().__init__()
        self.intervals = intervals
        self.cool_file = cool_file
        self.ignore_n_diags = ignore_n_diags
        self.resolution = resolution
        self.balance = balance
        self.genome = genome
        self.bigwig_files = bigwig_files
        self.bigwig_signal_max_clip = bigwig_signal_max_clip
        self.target_crop_size = target_crop_size
        self.ignore_n_diags = ignore_n_diags
        self.target_normalization = target_normalization

        # whether in prediction mode
        self.prediction_mode = False

        # determine cool file type
        if cool_file.endswith(".mcool"):
            # mcool file, use resolution
            if resolution is None:
                raise ValueError("Resolution must be specified for mcool files.")
            self.cool = cooler.Cooler(f"{cool_file}::resolutions/{resolution}")
        else:
            # cool file, use default resolution
            self.cool = cooler.Cooler(cool_file)
            self.resolution = int(self.cool.info["bin-size"])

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
            mat = self.cool.matrix(balance=self.balance).fetch(region)
            mat = np.log2(mat + 1)

        elif self.target_normalization == "ove":
            mat = self.cool.matrix(balance=True).fetch(region)

            # clip the diagonal values to the median of the diagonal
            clipval = np.nanmedian(np.diag(mat, self.ignore_n_diags))
            for i in range(-self.ignore_n_diags + 1, self.ignore_n_diags):
                set_diag(mat, clipval, i)
            mat = np.clip(mat, 0, clipval)

            smoothed = adaptive_coarsegrain(
                mat,
                self.cool.matrix(balance=False).fetch(region),
                cutoff=2,
                max_levels=8,
            )
            ove = observed_over_expected(smoothed, ~np.isnan(smoothed))[0]
            ove = np.log(ove)
            clip = 2
            ove = np.clip(ove, -clip, clip)
            ove = interp_nan(ove)
            for i in range(-self.ignore_n_diags + 1, self.ignore_n_diags):
                set_diag(ove, 0, i)
            return ove
        else:
            raise ValueError(
                f"Unknown target normalization: {self.target_normalization}"
            )

        # Replace NaN values with zero, previous step may introduce NaNs when using balance
        # or when the region is not present in the cooler file.
        # mat = np.nan_to_num(mat, copy=False, nan=0)

        # if self.ignore_n_diags > 0:
        #     # ignore the first n diagonals
        #     mat = np.triu(mat, k=self.ignore_n_diags)
        #     mat = mat + mat.T

        # maximum clip at a certain quantile
        # mat = np.clip(mat, a_min=0, a_max=self.max_hic_clip)
        # quantile = np.quantile(mat, self.max_hic_clip_quantile)
        # if quantile > 0:
        #     mat = np.clip(mat, a_min=0, a_max=quantile)

        return mat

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
        df = self.intervals.iloc[[idx]]
        chrom = df.chrom.values[0]
        start = df.start.values[0]
        end = df.end.values[0]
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
        label = torch.tensor(self.fetch_region(region), dtype=torch.float32)

        if self.bigwig_files is not None:
            bw_signal = grelu.io.bigwig.read_bigwig(
                df, self.bigwig_files, aggfunc=None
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

        # crop transformer output
        if self.target_crop_size > 0:
            label = label[
                self.target_crop_size : -self.target_crop_size,
                self.target_crop_size : -self.target_crop_size,
            ]

        return seq, label
