"""
ChromatinInteractionDataset — PyTorch Dataset for chromatin-interaction maps.

Loads Hi-C / HiChIP / Micro-C contact matrices from ``.cool`` / ``.mcool``
files, with optional one-hot-encoded DNA sequence, bigwig epigenomic signals,
and ASCAT CNV tracks as model inputs.  Supports stochastic augmentation via
reverse-complement (RC) and sequence shift.
"""

from __future__ import annotations

import logging
from typing import Optional, Union, cast

import cooler
import grelu.io.bigwig
import grelu.sequence.format
import grelu.sequence.utils
import numpy as np
import pandas as pd
import pyranges as pr
import torch
from torch.utils.data import Dataset

from epifold.data.cnv_utils import get_cnv_track, load_cnv_segments
from epifold.data.normalization import normalize_akita, normalize_log2, normalize_orca
from epifold.utils import HG38_CHROM_SIZES

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class ChromatinInteractionDataset(Dataset):
    """PyTorch dataset for chromatin interaction prediction.

    Each sample consists of:

    * **Input** — one-hot-encoded DNA sequence ``(4, L)`` optionally
      concatenated with bigwig signal channels and/or a CNV track.
    * **Target** — normalised contact matrix (or its upper triangle) from one
      or more ``.cool`` files.

    Two modes of operation are supported:

    Fixed-interval mode
        Supply a ``pd.DataFrame`` of genomic intervals via *intervals*.
        ``__len__`` equals the number of rows.

    Random-interval mode
        Pass ``intervals=None`` and set *random_samples_per_epoch* /
        *random_window_bins*.  Each call to ``__getitem__`` draws a fresh
        random window.

    Stochastic augmentation (independent of mode):

    * **Reverse complement** — applied with probability *rc_prob*.
    * **Sequence shift** — applied with probability *shift_prob*; the shift
      magnitude is drawn uniformly from ``[-max_seq_shift, max_seq_shift]``.

    Parameters
    ----------
    intervals : pd.DataFrame or None
        DataFrame with columns ``chrom``, ``start``, ``end``.
        ``None`` activates random-interval mode.
    cool_files : str or list[str]
        Path(s) to ``.cool`` / ``.mcool`` files.
    resolution : int, optional
        Bin resolution (required for ``.mcool``).
    balance : bool
        Use ICE-balanced matrix for *log2* normalisation (default ``False``).
    genome : str
        Genome assembly (default ``'hg38'``).
    bigwig_files : str or list[str], optional
        Bigwig paths for epigenomic signal input channels.
    bigwig_transforms : str or list[str], optional
        Per-channel transform: ``'log'``, ``'sqrt'``, or ``'none'``.
    target_crop_size : int
        Bins to crop from each matrix edge (default ``0``).
    target_normalization : str
        ``'log2'``, ``'akita'``, or ``'orca'``.
    target_min_clip, target_max_clip : float, optional
        Value clipping bounds applied after normalisation.
    akita_clip : float, optional
        Symmetric bound for Akita log(O/E) values.
    orca_expected_npy : str or list[str], optional
        Pre-computed expected-values ``.npy`` for Orca pipeline.
    orca_downsample_to : int, optional
        Block-average target dimension for Orca.
    rc_prob : float
        Probability of reverse-complement augmentation (default ``0.0``).
    shift_prob : float
        Probability of random sequence shift augmentation (default ``0.0``).
    max_seq_shift : int
        Maximum shift in bp (default ``0``).
    cnv_file : str, optional
        ASCAT ``.seg.txt`` path.  If provided, a per-base copy-number channel
        is concatenated to the input.
    cnv_log_transform : bool
        Apply ``log2(CN / 2 + 1)`` to center diploid at ~1 (default ``True``).
    random_samples_per_epoch : int, optional
        Epoch size in random-interval mode.
    random_window_bins : int, optional
        Window width in bins for random-interval mode.
    random_nan_ratio_threshold : float, optional
        Reject random windows whose diagonal NaN fraction exceeds this value.
    random_max_retries : int
        Maximum attempts to find a valid random window (default ``1000``).
    use_chroms : list[str], optional
        Restrict to these chromosomes.  In random mode, filters the bin
        table; in fixed mode, filters ``intervals``.
    """

    VALID_NORMALIZATIONS = ("log2", "akita", "orca")
    VALID_GENOMES = ("hg38",)

    def __init__(
        self,
        intervals: Optional[pd.DataFrame],
        cool_files: Union[str, list[str]],
        resolution: Optional[int] = None,
        balance: bool = False,
        genome: str = "hg38",
        # ---- optional epigenomic data ----
        bigwig_files: Optional[Union[str, list[str]]] = None,
        bigwig_transforms: Optional[Union[str, list[str]]] = None,
        # ---- target processing ----
        target_crop_size: int = 0,
        target_normalization: str = "log2",
        target_min_clip: Optional[float] = None,
        target_max_clip: Optional[float] = None,
        # ---- akita-specific ----
        akita_clip: float | None = 2.0,
        # ---- orca-specific ----
        orca_expected_npy: Optional[Union[str, list[str]]] = None,
        orca_downsample_to: Optional[int] = None,
        # ---- aux targets ----
        orca_aux_bed_file: Optional[str] = None,
        orca_aux_features_file: Optional[str] = None,
        # ---- stochastic augmentation ----
        rc_prob: float = 0.0,
        shift_prob: float = 0.0,
        max_seq_shift: int = 0,
        # ---- CNV data ----
        cnv_file: Optional[str] = None,
        cnv_log_transform: bool = True,
        # ---- random-interval mode ----
        random_samples_per_epoch: Optional[int] = None,
        random_window_bins: Optional[int] = None,
        random_nan_ratio_threshold: Optional[float] = None,
        random_max_retries: int = 1000,
        use_chroms: Optional[list[str]] = None,
        verbose: bool = False,
        dataset_name: str = "dataset",
    ):
        super().__init__()

        # ---- input validation ----
        if genome not in self.VALID_GENOMES:
            raise ValueError(
                f"Unknown genome: '{genome}'. Options: {self.VALID_GENOMES}"
            )
        if target_normalization not in self.VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unknown target_normalization: '{target_normalization}'. "
                f"Options: {self.VALID_NORMALIZATIONS}"
            )

        if target_normalization == "orca" and orca_expected_npy is None:
            raise ValueError(
                "orca_expected_npy must be specified when target_normalization='orca'"
            )
        self.random_mode = intervals is None

        if self.random_mode:
            logger.info(
                "No intervals provided — random sampling mode enabled. "
                "Each __getitem__ call will draw a random genomic window."
            )
            if random_samples_per_epoch is None or random_window_bins is None:
                raise ValueError(
                    "When intervals is None, random_samples_per_epoch and "
                    "random_window_bins must be provided."
                )
        elif intervals is not None and len(intervals) == 0:
            raise ValueError("intervals is empty.")

        # ---- store parameters ----
        self.intervals = intervals
        self.cool_files = cool_files
        self.resolution = resolution
        self.balance = balance
        self.genome = genome
        self.bigwig_files = bigwig_files
        self.target_crop_size = target_crop_size
        self.target_normalization = target_normalization
        self.target_min_clip = target_min_clip
        self.target_max_clip = target_max_clip
        self.akita_clip = akita_clip
        self.orca_expected_npy = orca_expected_npy
        self.orca_downsample_to = orca_downsample_to

        # ---- aux targets ----
        self.aux_pr = None
        self.aux_features = None
        if orca_aux_bed_file is not None and orca_aux_features_file is not None:
            logger.info(f"Loading auxiliary targets from {orca_aux_bed_file}...")
            self.aux_features = np.loadtxt(orca_aux_features_file, dtype=str).tolist()
            df = pd.read_csv(
                orca_aux_bed_file,
                sep="\t",
                header=None,
                usecols=[0, 1, 2, 3],
                names=["Chromosome", "Start", "End", "Feature"],
            )
            # Filter df to only include features in aux_features list to save memory
            df = df[df["Feature"].isin(self.aux_features)]
            self.aux_pr = pr.PyRanges(df)
            logger.info(f"Loaded {len(df)} auxiliary features.")

        self.rc_prob = rc_prob
        self.shift_prob = shift_prob
        self.max_seq_shift = max_seq_shift
        self.cnv_file = cnv_file
        self.cnv_log_transform = cnv_log_transform
        self.random_samples_per_epoch = random_samples_per_epoch
        self.random_window_bins = random_window_bins
        self.random_nan_ratio_threshold = random_nan_ratio_threshold
        self.random_max_retries = random_max_retries
        self.use_chroms = use_chroms
        self.verbose = verbose
        self.dataset_name = dataset_name

        # Whether in prediction mode (return input only, no label)
        self.prediction_mode = False

        # ---- deferred setup ----
        self._load_cool_files()
        self._detect_chrom_naming()
        self._setup_bigwig_transforms(bigwig_transforms)
        self._load_cnv_data()

        if self.random_mode:
            assert self.resolution is not None
            self.random_window_bins = int(self.random_window_bins)
            self.random_samples_per_epoch = int(self.random_samples_per_epoch)
            self.random_window_bp = self.random_window_bins * int(self.resolution)
            self.random_bin_df = self.cool[0].bins()[:]
            if self.use_chroms is not None:
                self.random_bin_df = self.random_bin_df[
                    self.random_bin_df["chrom"].isin(self.use_chroms)
                ].reset_index(drop=True)
                logger.info("Random mode restricted to chroms: %s", self.use_chroms)
        else:
            # Filter fixed intervals by use_chroms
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
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _load_cool_files(self) -> None:
        """Open cooler objects and infer resolution when applicable."""
        files = (
            [self.cool_files]
            if isinstance(self.cool_files, str)
            else list(self.cool_files)
        )

        self.cool: list[cooler.Cooler] = []
        for path in files:
            if path.endswith(".mcool"):
                if self.resolution is None:
                    raise ValueError("Resolution must be specified for mcool files.")
                self.cool.append(
                    cooler.Cooler(f"{path}::resolutions/{self.resolution}")
                )
            else:
                clr = cooler.Cooler(path)
                self.cool.append(clr)
                self.resolution = int(clr.info["bin-size"])

        # Validate orca expected-values list length
        if self.orca_expected_npy is not None:
            if isinstance(self.orca_expected_npy, str):
                self.orca_expected_npy = [self.orca_expected_npy] * len(self.cool)
            if len(self.orca_expected_npy) != len(self.cool):
                raise ValueError(
                    f"orca_expected_npy length ({len(self.orca_expected_npy)}) "
                    f"must match cool_files length ({len(self.cool)})"
                )

    def _detect_chrom_naming(self) -> None:
        """Detect ``chr`` prefix conventions in cool files and intervals."""
        cool_chroms = self.cool[0].chroms()[:]["name"].tolist()
        self._cool_has_chr_prefix = any(c.startswith("chr") for c in cool_chroms)

        if self.intervals is not None:
            self._interval_has_chr_prefix = any(
                str(c).startswith("chr") for c in self.intervals["chrom"].astype(str)
            )
        else:
            self._interval_has_chr_prefix = self._cool_has_chr_prefix

    def _setup_bigwig_transforms(
        self, transforms: Optional[Union[str, list[str]]]
    ) -> None:
        """Convert transform name strings to callable functions."""
        if transforms is None:
            self.bigwig_transforms = None
            return

        if isinstance(transforms, str):
            transforms = [transforms]

        _map = {
            "log": lambda x: np.log(x + 1),
            "sqrt": lambda x: np.sqrt(x),
            "none": lambda x: x,
            None: lambda x: x,
        }
        self.bigwig_transforms = []
        for t in transforms:
            if t not in _map:
                raise ValueError(
                    f"Unknown bigwig transform: '{t}'. Options: 'log', 'sqrt', 'none'"
                )
            self.bigwig_transforms.append(_map[t])

    def _load_cnv_data(self) -> None:
        """Load CNV segments if a file was provided."""
        self.cnv_df = load_cnv_segments(self.cnv_file) if self.cnv_file else None

    def _sample_random_interval(self) -> tuple[str, int, int]:
        """Draw one valid random interval from cooler bins.

        Samples a bin-aligned start from ``clr.bins()``, constructs a window
        of ``random_window_bp``, and (optionally) rejects windows whose
        diagonal NaN fraction exceeds ``random_nan_ratio_threshold``.
        """
        rng = np.random.default_rng()
        matrix_fetcher = self.cool[0].matrix()

        for t in range(self.random_max_retries):
            row = self.random_bin_df.iloc[int(rng.integers(0, len(self.random_bin_df)))]
            chrom = str(row["chrom"])
            start = int(row["start"])
            end = start + self.random_window_bp

            chrom_len = HG38_CHROM_SIZES[chrom]
            if end > chrom_len:
                continue

            mat = matrix_fetcher.fetch((chrom, start, end))
            diag = np.diag(mat)
            nan_ratio = float(np.isnan(diag).sum() / len(diag))

            if (
                self.random_nan_ratio_threshold is None
                or nan_ratio <= self.random_nan_ratio_threshold
            ):
                return chrom, start, end

        raise RuntimeError(
            f"Failed to sample a valid random interval after "
            f"{self.random_max_retries} retries "
            f"(threshold={self.random_nan_ratio_threshold})."
        )

    # ------------------------------------------------------------------
    # Chromosome naming helpers
    # ------------------------------------------------------------------

    def _convert_chrom_name(self, chrom: str) -> str:
        """Convert interval chromosome name to cool file convention."""
        chrom = str(chrom)
        has_chr = chrom.startswith("chr")
        if self._cool_has_chr_prefix and not has_chr:
            return f"chr{chrom}"
        if not self._cool_has_chr_prefix and has_chr:
            return chrom[3:]
        return chrom

    def _convert_cool_to_interval_chrom(self, chrom: str) -> str:
        """Convert cool chromosome name to interval/genome convention."""
        chrom = str(chrom)
        has_chr = chrom.startswith("chr")
        if self._interval_has_chr_prefix and not has_chr:
            return f"chr{chrom}"
        if not self._interval_has_chr_prefix and has_chr:
            return chrom[3:]
        return chrom

    # ------------------------------------------------------------------
    # Target (contact matrix) fetching
    # ------------------------------------------------------------------

    def fetch_region(self, region: str) -> np.ndarray:
        """Fetch and normalise contact data for *region*.

        Parameters
        ----------
        region : str
            Genomic region, e.g. ``'chr1:0-1000000'``.

        Returns
        -------
        np.ndarray
            Array of shape ``(n_tasks, ...)`` whose spatial dimensions depend
            on *target_shape*.
        """
        dat = []

        for i, clr in enumerate(self.cool):
            if self.target_normalization == "log2":
                matrix = normalize_log2(clr, region, balance=self.balance)

            elif self.target_normalization == "akita":
                matrix = normalize_akita(
                    clr,
                    region,
                    clip=self.akita_clip,
                )

            elif self.target_normalization == "orca":
                assert self.orca_expected_npy is not None
                matrix = normalize_orca(
                    clr,
                    region,
                    expected_npy=cast(list[str], self.orca_expected_npy)[i],
                    downsample_to=self.orca_downsample_to,
                )

            dat.append(matrix)

        # Crop edges
        if self.target_crop_size > 0:
            c = self.target_crop_size
            dat = [d[c:-c, c:-c] for d in dat]

        return np.stack(dat)

    # ------------------------------------------------------------------
    # Reverse-complement helpers
    # ------------------------------------------------------------------

    def _reverse_complement_target(self, target: torch.Tensor) -> torch.Tensor:
        """Reverse-complement the contact-matrix target ``(T, N, N)``."""
        return torch.flip(target, dims=[1, 2])

    # ------------------------------------------------------------------
    # Stochastic augmentation
    # ------------------------------------------------------------------

    def _apply_stochastic_augmentation(self, chrom: str, start: int, end: int) -> dict:
        """Decide RC and shift for this sample at access time.

        Parameters
        ----------
        chrom : str
            Chromosome (interval convention, for boundary checking).
        start, end : int
            Original interval coordinates.

        Returns
        -------
        dict
            Augmentation record with keys:
            ``new_start``, ``new_end`` — (possibly shifted) sequence coords;
            ``apply_rc`` — whether to reverse-complement;
            ``shift`` — applied shift in bp (0 if none).
        """
        apply_rc = (self.rc_prob > 0) and (np.random.random() < self.rc_prob)
        shift = 0

        if self.shift_prob > 0 and self.max_seq_shift > 0:
            if np.random.random() < self.shift_prob:
                shift = np.random.randint(-self.max_seq_shift, self.max_seq_shift + 1)
                chrom_size = HG38_CHROM_SIZES.get(chrom)
                if chrom_size is not None:
                    # Clamp shift so new_start >= 0 and new_end <= chrom_size
                    shift = max(shift, -start)
                    shift = min(shift, chrom_size - end)
                shift = int(shift)

        return {
            "new_start": start + shift,
            "new_end": end + shift,
            "apply_rc": apply_rc,
            "shift": shift,
        }

    # ------------------------------------------------------------------
    # Input construction helpers
    # ------------------------------------------------------------------

    def _build_sequence(
        self, chrom: str, new_start: int, new_end: int, apply_rc: bool
    ) -> torch.Tensor:
        """One-hot encode DNA sequence, optionally with bigwig / CNV channels.

        Parameters
        ----------
        chrom : str
            Chromosome (interval naming convention).
        new_start, new_end : int
            Sequence coordinates (possibly shifted by augmentation).
        apply_rc : bool
            Whether to reverse-complement all input channels.

        Returns
        -------
        torch.Tensor
            Input tensor of shape ``(C, L)`` where *C* includes one-hot DNA
            channels plus any bigwig / CNV channels.
        """
        interval_df = pd.DataFrame(
            {"chrom": [chrom], "start": [new_start], "end": [new_end]}
        )

        # DNA one-hot encoding
        seq = grelu.sequence.format.convert_input_type(
            interval_df, "indices", genome=self.genome
        )
        if apply_rc:
            seq = grelu.sequence.utils.reverse_complement(seq, input_type="indices")
        seq = grelu.sequence.format.indices_to_one_hot(cast(np.ndarray, seq))[0]

        # Bigwig channels
        if self.bigwig_files is not None:
            bw_signal = grelu.io.bigwig.read_bigwig(
                interval_df, self.bigwig_files, aggfunc=None
            )[0]
            if self.bigwig_transforms is not None:
                for i, transform in enumerate(self.bigwig_transforms):
                    bw_signal[i] = transform(bw_signal[i])
            bw_signal = torch.tensor(bw_signal, dtype=torch.float32)
            if apply_rc:
                bw_signal = torch.flip(bw_signal, dims=[1])
            seq = torch.cat([seq, bw_signal], dim=0)

        # CNV channel
        if self.cnv_df is not None:
            cnv_track = get_cnv_track(self.cnv_df, chrom, new_start, new_end)
            if self.cnv_log_transform:
                cnv_track = np.log2(cnv_track / 2.0 + 1.0)
            cnv_track = torch.tensor(cnv_track, dtype=torch.float32).unsqueeze(
                0
            )  # (1, L)
            if apply_rc:
                cnv_track = torch.flip(cnv_track, dims=[1])
            seq = torch.cat([seq, cnv_track], dim=0)

        return seq

    def _fetch_target(
        self, cool_chrom: str, start: int, end: int, apply_rc: bool
    ) -> torch.Tensor:
        """Fetch, normalise, clip, and optionally RC the contact-matrix target.

        Parameters
        ----------
        cool_chrom : str
            Chromosome in cool file naming convention.
        start, end : int
            Original (un-shifted) region coordinates.
        apply_rc : bool
            Whether to reverse-complement the target matrix.

        Returns
        -------
        torch.Tensor
            Target tensor of shape ``(T, N, N)``.
        """
        region = f"{cool_chrom}:{start}-{end}"
        label = torch.tensor(self.fetch_region(region), dtype=torch.float32)

        if apply_rc:
            label = self._reverse_complement_target(label)
        if self.target_max_clip is not None:
            label = torch.clamp(label, max=self.target_max_clip)
        if self.target_min_clip is not None:
            label = torch.clamp(label, min=self.target_min_clip)

        return label

    def _fetch_aux_target(
        self, chrom: str, start: int, end: int
    ) -> Optional[torch.Tensor]:
        """Fetch auxiliary 1D targets for the region if specified.

        Parameters
        ----------
        chrom : str
            Chromosome name (interval naming convention).
        start, end : int
            Region coordinates.

        Returns
        -------
        torch.Tensor or None
            Target tensor of shape ``(n_features, n_chunks)``.
        """
        if self.aux_pr is None or self.aux_features is None:
            return None

        chunk_size = self.resolution
        assert chunk_size is not None
        n_chunks = (end - start) // chunk_size

        # Create ranges for the chunks
        chunk_starts = np.arange(start, end, chunk_size)
        chunk_ends = chunk_starts + chunk_size

        # We need a dataframe for PyRanges to query
        query_df = pd.DataFrame(
            {
                "Chromosome": [chrom] * n_chunks,
                "Start": chunk_starts,
                "End": chunk_ends,
                "chunk_idx": np.arange(n_chunks),
            }
        )
        query_pr = pr.PyRanges(query_df)

        # Intersect with the auxiliary PyRanges object
        intersected = query_pr.join(self.aux_pr).df

        # Build the multi-hot feature matrix (n_features, n_chunks)
        label_1d = np.zeros((len(self.aux_features), n_chunks), dtype=np.float32)

        if not intersected.empty:
            # Map features to their indices
            feature_idx_map = {feat: i for i, feat in enumerate(self.aux_features)}
            # Map chunk indices and feature indices where overlaps exist
            intersected["feat_idx"] = intersected["Feature"].map(feature_idx_map)
            valid_overlaps = intersected.dropna(subset=["feat_idx"])

            chunk_indices = valid_overlaps["chunk_idx"].values.astype(int)
            feat_indices = valid_overlaps["feat_idx"].values.astype(int)

            # Any overlap gets a 1
            label_1d[feat_indices, chunk_indices] = 1.0

        label_1d = torch.tensor(label_1d)

        return label_1d

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        if self.random_mode:
            return int(self.random_samples_per_epoch)  # type: ignore[arg-type]
        assert self.intervals is not None
        return len(self.intervals)

    def __getitem__(self, idx: int):
        # ---- 1. Resolve original coordinates ----
        if self.random_mode:
            cool_chrom, start, end = self._sample_random_interval()
            chrom = self._convert_cool_to_interval_chrom(cool_chrom)
        else:
            assert self.intervals is not None
            interval = self.intervals.iloc[idx]
            chrom = interval.chrom
            start = int(interval.start)
            end = int(interval.end)
            cool_chrom = self._convert_chrom_name(chrom)

        # ---- 2. Stochastic augmentation for input sequence ----
        aug = self._apply_stochastic_augmentation(chrom, start, end)
        new_start = aug["new_start"]
        new_end = aug["new_end"]
        apply_rc = aug[
            "apply_rc"
        ]  # Boolean value, True if reverse complement is applied

        if self.verbose:
            v_logger = logging.getLogger("dataset_verbose")
            msg = f"[{self.dataset_name.upper()}] {chrom}:{start}-{end}"
            if apply_rc or new_start != start:
                msg += f" -> {chrom}:{new_start}-{new_end} (rc={apply_rc}, shift={aug['shift']})"
            v_logger.info(msg)

        # ---- 3. Build input (sequence + optional channels) ----
        seq = self._build_sequence(chrom, new_start, new_end, apply_rc)

        if self.prediction_mode:
            return seq

        # ---- 4. Fetch target (uses original un-shifted region) ----
        label = self._fetch_target(cool_chrom, start, end, apply_rc)

        # ---- 5. Fetch 1D aux target (uses shifted region) ----
        label_1d = self._fetch_aux_target(chrom, new_start, new_end)

        if label_1d is not None:
            return seq, label, label_1d

        return seq, label
