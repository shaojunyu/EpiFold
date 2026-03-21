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
)
from epifold.utils import HG38_CHROM_SIZES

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
    random_nan_ratio_threshold : float, optional
        Reject random windows whose diagonal NaN fraction exceeds this.
    random_max_retries : int
        Maximum attempts to find a valid random window (default ``1000``).
    use_chroms : list[str], optional
        Restrict to these chromosomes.
    """

    def __init__(
        self,
        intervals: Optional[pd.DataFrame],
        input_sources: Sequence[GenomicFeatureSource],
        target_source: CoolFeatureSource,
        # ---- stochastic augmentation ----
        rc_prob: float = 0.0,
        shift_prob: float = 0.0,
        max_seq_shift: int = 0,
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
        self.input_sources = list(input_sources)
        self.target_source = target_source
        self.resolution = target_source.resolution

        self.rc_prob = rc_prob
        self.shift_prob = shift_prob
        self.max_seq_shift = max_seq_shift
        self.random_samples_per_epoch = random_samples_per_epoch
        self.random_window_bins = random_window_bins
        self.random_nan_ratio_threshold = random_nan_ratio_threshold
        self.random_max_retries = random_max_retries
        self.use_chroms = use_chroms
        self.verbose = verbose
        self.dataset_name = dataset_name

        # Whether in prediction mode (return input only, no label)
        self.prediction_mode = False

        # ---- detect chromosome naming conventions ----
        self._detect_chrom_naming()

        # ---- setup random mode ----
        if self.random_mode:
            self.random_window_bins = int(self.random_window_bins)  # type: ignore
            self.random_samples_per_epoch = int(self.random_samples_per_epoch)  # type: ignore
            self.random_window_bp = self.random_window_bins * self.resolution
            self.random_bin_df = self.target_source.coolers[0].bins()[:]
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
    # Chrom naming
    # ------------------------------------------------------------------

    def _detect_chrom_naming(self) -> None:
        cool_chroms = self.target_source.coolers[0].chroms()[:]["name"].tolist()
        self._cool_has_chr_prefix = any(c.startswith("chr") for c in cool_chroms)

        if self.intervals is not None:
            self._interval_has_chr_prefix = any(
                str(c).startswith("chr") for c in self.intervals["chrom"].astype(str)
            )
        else:
            self._interval_has_chr_prefix = self._cool_has_chr_prefix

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
    # Random sampling
    # ------------------------------------------------------------------

    def _sample_random_interval(self) -> tuple[str, int, int]:
        rng = np.random.default_rng()
        matrix_fetcher = self.target_source.coolers[0].matrix()

        for _ in range(self.random_max_retries):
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
    # Stochastic augmentation
    # ------------------------------------------------------------------

    def _apply_stochastic_augmentation(self, chrom: str, start: int, end: int) -> dict:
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

        return {
            "new_start": start + shift,
            "new_end": end + shift,
            "apply_rc": apply_rc,
            "shift": shift,
        }

    # ------------------------------------------------------------------
    # Input construction
    # ------------------------------------------------------------------

    def _build_input(
        self, chrom: str, new_start: int, new_end: int, apply_rc: bool
    ) -> torch.Tensor:
        """Concatenate all input sources into a single ``(C, L)`` tensor.

        Each source's ``fetch(rc=apply_rc)`` is called; the source itself
        decides how to handle the RC augmentation (base complementing for
        DNA, length-axis flip for signal tracks, etc.).
        """
        channels = [
            src.fetch(chrom, new_start, new_end, rc=apply_rc)
            for src in self.input_sources
        ]
        combined = np.concatenate(channels, axis=0)  # (C_total, L)
        return torch.tensor(combined, dtype=torch.float32)

    def _fetch_target(
        self, cool_chrom: str, start: int, end: int, apply_rc: bool
    ) -> torch.Tensor:
        """Fetch, normalise, clip, and optionally RC the contact-matrix target."""
        label_np = self.target_source.fetch(cool_chrom, start, end, rc=apply_rc)
        return torch.tensor(label_np, dtype=torch.float32)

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

        # ---- 2. Stochastic augmentation ----
        aug = self._apply_stochastic_augmentation(chrom, start, end)
        new_start = aug["new_start"]
        new_end = aug["new_end"]
        apply_rc = aug["apply_rc"]

        if self.verbose:
            v_logger = logging.getLogger("dataset_verbose")
            msg = f"[{self.dataset_name.upper()}] {chrom}:{start}-{end}"
            if apply_rc or new_start != start:
                msg += f" -> {chrom}:{new_start}-{new_end} (rc={apply_rc}, shift={aug['shift']})"
            v_logger.info(msg)

        # ---- 3. Build input (sequence + optional channels) ----
        seq = self._build_input(chrom, new_start, new_end, apply_rc)

        if self.prediction_mode:
            return seq

        # ---- 4. Fetch target (uses original un-shifted region) ----
        label = self._fetch_target(cool_chrom, start, end, apply_rc)

        return seq, label
