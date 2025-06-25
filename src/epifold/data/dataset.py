"""
ChromatinInteractionDataset — PyTorch Dataset for chromatin-interaction maps.

Composes :class:`~epifold.data.sources.GenomicFeatureSource` instances for
both **inputs** (DNA sequence, bigwig signals, CNV tracks, etc.) and
**targets** (Hi-C / HiChIP / Micro-C contact matrices).

Supports stochastic augmentation via reverse-complement (RC) and sequence
shift.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from epifold.data.sources import (
    CoolFeatureSource,
    GenomicFeatureSource,
    InterCoolFeatureSource,
)
from epifold.utils import HG38_CHROM_SIZES, CHROM_TO_IDX, N_HG38_CHROM

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ChromatinInteractionDataset(Dataset):
    """PyTorch dataset for chromatin interaction prediction.

    Each sample consists of:

    * **Input** — concatenation of all *input_sources* channels ``(C_total, L)``.
    * **Target** — normalised contact matrix from a :class:`CoolFeatureSource`.

    Two modes of operation:

    Fixed-interval mode
        Supply a ``pd.DataFrame`` of genomic intervals via *intervals*.
    Random-interval mode
        Pass ``intervals=None`` and set *random_samples_per_epoch* /
        *random_window_bins*.

    Parameters
    ----------
    intervals : pd.DataFrame or None
        DataFrame with columns ``chrom``, ``start``, ``end``.
    input_sources : list[GenomicFeatureSource]
        Ordered list of 1-D input feature sources.  Their outputs are
        concatenated along the channel axis.  The first source is typically
        :class:`SequenceFeatureSource`.
    target_source : CoolFeatureSource
        The 2-D target feature source (contact matrices).
    rc_prob : float
        Probability of reverse-complement augmentation (default ``0.0``).
    shift_prob : float
        Probability of random sequence shift (default ``0.0``).
    max_seq_shift : int
        Maximum shift in bp (default ``0``).
    random_samples_per_epoch, random_window_bins : int, optional
        Required for random-interval mode.
    random_window_bp : int, optional
        Exact random-window length in base pairs. If omitted, derive it from
        ``random_window_bins * resolution``.
    random_nan_ratio_threshold : float, optional
        Reject random windows whose diagonal NaN fraction exceeds this.
    random_max_retries : int
        Maximum attempts to find a valid random window (default ``1000``).
    use_chroms : list[str], optional
        Restrict to these chromosomes.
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
        # data augmentation
        rc: bool = False,  # reverse complement
        max_seq_shift: int = 0,  # max shift of input DNA seq
        seed: int = 0,  # random seed for data augmentation
    ):
        super().__init__()

        self.random_mode = intervals is None

        if self.random_mode:
            logger.info("No intervals provided — random sampling mode enabled.")
            if random_samples_per_epoch is None or random_window_bins is None:
                raise ValueError(
                    "When intervals is None, random_samples_per_epoch and "
                    "random_window_bins must be provided."
                )
        elif intervals is not None and len(intervals) == 0:
            raise ValueError("intervals is empty.")

        # ---- store parameters ----
        self.intervals = intervals
        self.cool_file = cool_file
        self.ignore_n_diags = ignore_n_diags
        self.resolution = resolution
        self.balance = balance
        self.genome = genome
        self.bigwig_files = bigwig_files
        self.bigwig_signal_max_clip = bigwig_signal_max_clip

        # Whether in prediction mode (return input only, no label)
        self.prediction_mode = False

        # ---- detect chromosome naming conventions ----
        self._detect_chrom_naming()

        # ---- setup random mode ----
        if self.random_mode:
            self.random_window_bins = int(self.random_window_bins)  # type: ignore
            self.random_samples_per_epoch = int(self.random_samples_per_epoch)  # type: ignore
            self.random_window_bp = (
                int(random_window_bp)
                if random_window_bp is not None
                else self.random_window_bins * self.resolution
            )
            self.random_bin_df = self.target_source.coolers[0].bins()[:]
            # Normalise cooler chrom names to internal "chr" convention
            self.random_bin_df["chrom"] = self.random_bin_df["chrom"].map(
                self._to_internal_chrom
            )
            if self.use_chroms is not None:
                # use_chroms already uses internal "chr" convention
                self.random_bin_df = self.random_bin_df[
                    self.random_bin_df["chrom"].isin(self.use_chroms)
                ].reset_index(drop=True)
                logger.info("Random mode restricted to chroms: %s", self.use_chroms)
                if len(self.random_bin_df) == 0:
                    cool_chroms_sample = (
                        self.target_source.coolers[0].chroms()[:]["name"].tolist()[:5]
                    )
                    raise ValueError(
                        f"random_bin_df is empty after chromosome filtering. "
                        f"use_chroms={self.use_chroms[:5]}..., "
                        f"cooler chroms (first 5)={cool_chroms_sample}..."
                    )
        else:
            # Normalise fixed-interval chrom names to internal "chr" convention
            if self.intervals is not None:
                self.intervals["chrom"] = self.intervals["chrom"].map(
                    self._to_internal_chrom
                )
            # Filter fixed intervals by use_chroms (both in internal convention)
            if self.use_chroms is not None and self.intervals is not None:
                self.intervals = self.intervals[
                    self.intervals["chrom"].isin(self.use_chroms)
                ].reset_index(drop=True)
                logger.info(
                    "Fixed intervals restricted to chroms: %s (%d rows)",
                    self.use_chroms,
                    len(self.intervals),
                )

    # ------------------------------------------------------------------
    # Chrom naming
    # ------------------------------------------------------------------
    #
    # Internal convention: always "chr1", "chr2", … (matching HG38_CHROM_SIZES).
    # External resources (cooler files) may use a different convention.
    # Conversion happens only at the boundary when fetching from external
    # resources.
    # ------------------------------------------------------------------

    def _detect_chrom_naming(self) -> None:
        """Detect whether the cooler file uses 'chr' prefix."""
        cool_chroms = self.target_source.coolers[0].chroms()[:]["name"].tolist()
        self._cool_has_chr_prefix = any(c.startswith("chr") for c in cool_chroms)

    @staticmethod
    def _to_internal_chrom(chrom: str) -> str:
        """Convert any chromosome name to internal 'chr'-prefixed convention."""
        chrom = str(chrom)
        if not chrom.startswith("chr"):
            return f"chr{chrom}"
        return chrom

    def _to_cool_chrom(self, chrom: str) -> str:
        """Convert internal 'chr'-prefixed name to the cooler's convention."""
        chrom = str(chrom)
        if self._cool_has_chr_prefix:
            # Cooler expects 'chr' prefix — ensure it's present
            if not chrom.startswith("chr"):
                return f"chr{chrom}"
            return chrom
        else:
            self.bigwig_transforms = None

        self.augment(rc, max_seq_shift, seed)

    def fetch_region(self, region: str) -> np.ndarray:
        """Fetch chromatin contact data at a region"""
        mat = self.cool.matrix(balance=self.balance).fetch(region)

        # Replace NaN values with zero, previous step may introduce NaNs when using balance
        # or when the region is not present in the cooler file.
        mat = np.nan_to_num(mat, copy=False, nan=0)

        if not self.balance:
            # log transform
            mat = np.log2(mat + 1)
        if self.ignore_n_diags > 0:
            # ignore the first n diagonals
            mat = np.triu(mat, k=self.ignore_n_diags)
            mat = mat + mat.T

        # maximum clip at a certain quantile
        # mat = np.clip(mat, a_min=0, a_max=self.max_hic_clip)
        # quantile = np.quantile(mat, self.max_hic_clip_quantile)
        # if quantile > 0:
        #     mat = np.clip(mat, a_min=0, a_max=quantile)

        # # scale to [0, 1]
        # mat = (mat - mat.min()) / (mat.max() - mat.min())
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

        # ---- 4. Fetch target — convert to cooler convention at the boundary ----
        cool_chrom = self._to_cool_chrom(chrom)
        label = self._fetch_target(cool_chrom, start, end, apply_rc)

        return seq, label


# ---------------------------------------------------------------------------
# Inter-chromosomal Dataset
# ---------------------------------------------------------------------------


class InterChromDataset(Dataset):
    """PyTorch dataset for **inter-chromosomal** interaction prediction.

    Each sample consists of:

    * **Input 1** — ``(C, L)`` features for region 1.
    * **Input 2** — ``(C, L)`` features for region 2.
    * **Target** — ``(T, N, N)`` inter-chromosomal contact matrix.

    Two modes of operation:

    Fixed-interval mode
        Supply a ``pd.DataFrame`` with columns
        ``chrom1, start1, end1, chrom2, start2, end2``.
    Random-interval mode
        Pass ``intervals=None`` and set *random_samples_per_epoch* /
        *random_window_bins*.

    Train / val / test splits are defined by **chromosome pairs**:
    a pair ``(c1, c2)`` is assigned to val if *either* chromosome is in
    ``val_chroms``, and to test if either is in ``test_chroms`` (but not
    val).  All other pairs go to train.
    """

    def __init__(
        self,
        intervals: Optional[pd.DataFrame],
        input_sources: Sequence[GenomicFeatureSource],
        target_source: InterCoolFeatureSource,
        # ---- stochastic augmentation ----
        rc_prob: float = 0.0,
        shift_prob: float = 0.0,
        max_seq_shift: int = 0,
        # ---- random-interval mode ----
        random_samples_per_epoch: Optional[int] = None,
        random_window_bins: Optional[int] = None,
        random_max_retries: int = 1000,
        # ---- signal-weighted sampling ----
        samples_per_epoch: Optional[int] = None,
        signal_alpha: float = 0.0,
        # ---- split control ----
        train_chroms: Optional[list[str]] = None,
        val_chroms: Optional[list[str]] = None,
        test_chroms: Optional[list[str]] = None,
        split_mode: str = "train",
        verbose: bool = False,
        dataset_name: str = "inter_dataset",
    ):
        super().__init__()

        self.random_mode = intervals is None

        if self.random_mode:
            logger.info("InterChromDataset: random sampling mode enabled.")
            if random_samples_per_epoch is None or random_window_bins is None:
                raise ValueError(
                    "When intervals is None, random_samples_per_epoch and "
                    "random_window_bins must be provided."
                )
        elif intervals is not None and len(intervals) == 0:
            raise ValueError("intervals is empty.")

        self.intervals = intervals
        self.input_sources = list(input_sources)
        self.target_source = target_source
        self.resolution = target_source.resolution

        self.rc_prob = rc_prob
        self.shift_prob = shift_prob
        self.max_seq_shift = max_seq_shift
        self.random_samples_per_epoch = random_samples_per_epoch
        self.random_window_bins = random_window_bins
        self.random_max_retries = random_max_retries
        self.verbose = verbose
        self.dataset_name = dataset_name

        self.prediction_mode = False

        self.train_chroms = train_chroms or list(HG38_CHROM_SIZES.keys())
        self.val_chroms = val_chroms or []
        self.test_chroms = test_chroms or []
        self.split_mode = split_mode

        self._detect_chrom_naming()

        # Only validate chromosome pairs in random mode
        if self.random_mode:
            self._allowed_pairs = self._get_allowed_pairs()
            if len(self._allowed_pairs) == 0:
                raise ValueError(
                    f"No chromosome pairs for split_mode='{split_mode}'. "
                    f"train={self.train_chroms[:3]}..., val={self.val_chroms[:3]}..., "
                    f"test={self.test_chroms[:3]}..."
                )
            logger.info(
                "InterChromDataset [%s]: %d allowed chromosome pairs",
                split_mode,
                len(self._allowed_pairs),
            )
        else:
            logger.info(
                "InterChromDataset [%s]: %d fixed intervals",
                split_mode,
                len(self.intervals),
            )

        if self.random_mode:
            self.random_window_bins = int(self.random_window_bins)
            self.random_samples_per_epoch = int(self.random_samples_per_epoch)
            self.random_window_bp = self.random_window_bins * self.resolution
            self._pair_weights = self._compute_pair_weights()

        # ---- signal-weighted sampling (fixed-interval mode only) ----
        self.samples_per_epoch = samples_per_epoch
        self.signal_alpha = signal_alpha
        self._weighted_sampling = False
        if (
            not self.random_mode
            and self.intervals is not None
            and samples_per_epoch is not None
            and signal_alpha > 0
            and "signal" in self.intervals.columns
        ):
            self._weighted_sampling = True
            self._setup_signal_weights()
        elif not self.random_mode and samples_per_epoch is not None:
            # Uniform sampling: equal weights for all intervals
            self._weighted_sampling = True
            n = len(self.intervals)
            self._sample_weights = np.ones(n) / n
            logger.info(
                "InterChromDataset [%s]: uniform subsampling, samples_per_epoch=%d",
                self.split_mode,
                self.samples_per_epoch,
            )

    def _setup_signal_weights(self) -> None:
        """Set up signal-based sampling weights."""
        signals = self.intervals["signal"].values.astype(np.float64)
        # Use layer-based weights: alpha^(layer-1)
        if "layer" in self.intervals.columns:
            layers = self.intervals["layer"].values.astype(np.float64)
            weights = self.signal_alpha ** (layers - 1)
        else:
            # Continuous: weight = (signal / median)^alpha
            median_signal = np.median(signals)
            if median_signal > 0:
                weights = (signals / median_signal) ** self.signal_alpha
            else:
                weights = np.ones(len(signals))

        self._sample_weights = weights / weights.sum()
        logger.info(
            "InterChromDataset [%s]: signal-weighted sampling, "
            "alpha=%.2f, samples_per_epoch=%d, weight range [%.4f, %.4f]",
            self.split_mode,
            self.signal_alpha,
            self.samples_per_epoch,
            self._sample_weights.min(),
            self._sample_weights.max(),
        )

    def _detect_chrom_naming(self) -> None:
        cool_chroms = self.target_source.coolers[0].chroms()[:]["name"].tolist()
        self._cool_has_chr_prefix = any(c.startswith("chr") for c in cool_chroms)

    @staticmethod
    def _to_internal_chrom(chrom: str) -> str:
        chrom = str(chrom)
        if not chrom.startswith("chr"):
            return f"chr{chrom}"
        return chrom

    def _to_cool_chrom(self, chrom: str) -> str:
        chrom = str(chrom)
        if self._cool_has_chr_prefix:
            if not chrom.startswith("chr"):
                return f"chr{chrom}"
            return chrom
        else:
            if chrom.startswith("chr"):
                return chrom[3:]
            return chrom

    def _get_allowed_pairs(self) -> list[tuple[str, str]]:
        all_chroms = list(HG38_CHROM_SIZES.keys())
        pairs = []
        for i, c1 in enumerate(all_chroms):
            for c2 in all_chroms[i + 1 :]:
                if self.split_mode == "train":
                    if (
                        c1 not in self.val_chroms + self.test_chroms
                        and c2 not in self.val_chroms + self.test_chroms
                    ):
                        pairs.append((c1, c2))
                elif self.split_mode == "val":
                    if c1 in self.val_chroms or c2 in self.val_chroms:
                        pairs.append((c1, c2))
                elif self.split_mode == "test":
                    if (c1 in self.test_chroms or c2 in self.test_chroms) and (
                        c1 not in self.val_chroms and c2 not in self.val_chroms
                    ):
                        pairs.append((c1, c2))
        return pairs

    def _compute_pair_weights(self) -> np.ndarray:
        weights = []
        for c1, c2 in self._allowed_pairs:
            s1 = HG38_CHROM_SIZES[c1] - self.random_window_bp
            s2 = HG38_CHROM_SIZES[c2] - self.random_window_bp
            if s1 <= 0 or s2 <= 0:
                weights.append(0.0)
            else:
                weights.append(float(s1 * s2))
        w = np.array(weights, dtype=np.float64)
        if w.sum() == 0:
            raise ValueError("All chromosome pairs have zero weight.")
        return w / w.sum()

    def _sample_random_inter_interval(self) -> tuple[str, int, int, str, int, int]:
        """Sample bin-aligned inter-chromosomal region pair.

        Returns coordinates aligned to resolution grid so that the Hi-C
        matrix is exactly (window_bins × window_bins).  Input augmentation
        (shift, RC) is applied separately in __getitem__.
        """
        rng = np.random.default_rng()
        res = self.resolution

        for _ in range(self.random_max_retries):
            idx = rng.choice(len(self._allowed_pairs), p=self._pair_weights)
            c1, c2 = self._allowed_pairs[idx]

            # Max bin index for each chromosome
            max_bin1 = (HG38_CHROM_SIZES[c1] - self.random_window_bp) // res
            max_bin2 = (HG38_CHROM_SIZES[c2] - self.random_window_bp) // res

            if max_bin1 <= 0 or max_bin2 <= 0:
                continue

            # Sample bin-aligned start positions
            bin1 = int(rng.integers(0, max_bin1))
            bin2 = int(rng.integers(0, max_bin2))
            start1 = bin1 * res
            end1 = start1 + self.random_window_bp
            start2 = bin2 * res
            end2 = start2 + self.random_window_bp

            return c1, start1, end1, c2, start2, end2

        raise RuntimeError(
            f"Failed to sample a valid random inter interval after "
            f"{self.random_max_retries} retries."
        )

    def _apply_augmentation(
        self, chrom: str, start: int, end: int
    ) -> tuple[int, int, bool]:
        apply_rc = (self.rc_prob > 0) and (np.random.random() < self.rc_prob)
        shift = 0

        if self.shift_prob > 0 and self.max_seq_shift > 0:
            if np.random.random() < self.shift_prob:
                shift = np.random.randint(-self.max_seq_shift, self.max_seq_shift + 1)
                chrom_size = HG38_CHROM_SIZES.get(chrom)
                if chrom_size is not None:
                    shift = max(shift, -start)
                    shift = min(shift, chrom_size - end)
                shift = int(shift)

        return start + shift, end + shift, apply_rc

    def _build_input(
        self, chrom: str, start: int, end: int, apply_rc: bool
    ) -> torch.Tensor:
        channels = [
            src.fetch(chrom, start, end, rc=apply_rc) for src in self.input_sources
        ]
        combined = np.concatenate(channels, axis=0)
        return torch.tensor(combined, dtype=torch.float32)

    def _fetch_target(
        self,
        cool_chrom1: str,
        start1: int,
        end1: int,
        cool_chrom2: str,
        start2: int,
        end2: int,
    ) -> torch.Tensor:
        label_np = self.target_source.fetch(
            cool_chrom1, start1, end1, cool_chrom2, start2, end2
        )
        return torch.tensor(label_np, dtype=torch.float32)

    def __len__(self) -> int:
        if self.random_mode:
            return int(self.random_samples_per_epoch)
        if self._weighted_sampling:
            return int(self.samples_per_epoch)
        assert self.intervals is not None
        return len(self.intervals)

    def __getitem__(self, idx: int):
        if self.random_mode:
            chrom1, start1, end1, chrom2, start2, end2 = (
                self._sample_random_inter_interval()
            )
        elif self._weighted_sampling:
            # Map idx to actual interval index using signal weights
            assert self.intervals is not None
            actual_idx = np.random.choice(len(self.intervals), p=self._sample_weights)
            row = self.intervals.iloc[actual_idx]
            chrom1 = self._to_internal_chrom(str(row.chrom1))
            start1, end1 = int(row.start1), int(row.end1)
            chrom2 = self._to_internal_chrom(str(row.chrom2))
            start2, end2 = int(row.start2), int(row.end2)
        else:
            assert self.intervals is not None
            row = self.intervals.iloc[idx]
            chrom1 = self._to_internal_chrom(str(row.chrom1))
            start1, end1 = int(row.start1), int(row.end1)
            chrom2 = self._to_internal_chrom(str(row.chrom2))
            start2, end2 = int(row.start2), int(row.end2)

        new_start1, new_end1, rc1 = self._apply_augmentation(chrom1, start1, end1)
        new_start2, new_end2, rc2 = self._apply_augmentation(chrom2, start2, end2)

        if self.verbose:
            v_logger = logging.getLogger("dataset_verbose")
            msg = (
                f"[{self.dataset_name.upper()}] "
                f"{chrom1}:{start1}-{end1} x {chrom2}:{start2}-{end2}"
            )
            if rc1 or rc2 or new_start1 != start1 or new_start2 != start2:
                msg += (
                    f" -> {chrom1}:{new_start1}-{new_end1}(rc={rc1}) x "
                    f"{chrom2}:{new_start2}-{new_end2}(rc={rc2})"
                )
            v_logger.info(msg)

        input1 = self._build_input(chrom1, new_start1, new_end1, rc1)
        input2 = self._build_input(chrom2, new_start2, new_end2, rc2)

        # Chromosome identity indices for inter-chrom model embeddings.
        chr1_idx = CHROM_TO_IDX.get(chrom1, N_HG38_CHROM - 1)
        chr2_idx = CHROM_TO_IDX.get(chrom2, N_HG38_CHROM - 1)

        if self.prediction_mode:
            return input1, input2, chr1_idx, chr2_idx

        cool_chrom1 = self._to_cool_chrom(chrom1)
        cool_chrom2 = self._to_cool_chrom(chrom2)
        label = self._fetch_target(cool_chrom1, start1, end1, cool_chrom2, start2, end2)

        return input1, input2, label, chr1_idx, chr2_idx
