"""
GenomicFeatureSource — Unified abstraction for genomic data I/O.

Each concrete source knows how to:
1. Open / load its backing file(s) once at construction time.
2. Extract features for an arbitrary genomic interval ``chr:start-end``.
3. Return a NumPy array with a well-defined shape contract.

Two shape families:

* **1-D sources** (inputs): return ``(C, L)`` where *C* is the number of
  channels and *L* is the region length in base-pairs.
* **2-D sources** (targets): return ``(T, N, N)`` where *T* is the number
  of tasks and *N* = region length / resolution.

Adding a new data format only requires subclassing
:class:`GenomicFeatureSource` and implementing :meth:`fetch`.
"""

from __future__ import annotations

import abc
import logging
from typing import Callable, Optional, Union, cast

import cooler
import grelu.io.bigwig
import grelu.sequence.format
import grelu.sequence.utils
import numpy as np
import pandas as pd
import pyranges as pr

from epifold.data.cnv_utils import get_cnv_track, load_cnv_segments
from epifold.data.normalization import (
    normalize_akita,
    normalize_corigami,
    normalize_log2,
    normalize_orca,
)

logger = logging.getLogger(__name__)


# =========================================================================
# Base class
# =========================================================================


class GenomicFeatureSource(abc.ABC):
    """Base class for all genomic feature sources.

    Parameters
    ----------
    name : str
        Human-readable name used in logging and error messages.
    """

    def __init__(self, name: str = "source"):
        self.name = name

    # ----- public API every subclass must implement ----------------------

    @abc.abstractmethod
    def fetch(
        self, chrom: str, start: int, end: int, *, rc: bool = False
    ) -> np.ndarray:
        """Extract features for a genomic region.

        Parameters
        ----------
        chrom : str
            Chromosome (e.g. ``'chr1'``).
        start, end : int
            0-based half-open interval ``[start, end)``.
        rc : bool
            If ``True``, return the reverse-complement augmented view.
            The exact transformation depends on the source type:

            * **1-D signal tracks** — flip along the length axis
              (``[:, ::-1]``).
            * **DNA sequence** — complement bases (A<->T, C<->G) then
              reverse.
            * **2-D contact matrices** — flip both spatial axes.

        Returns
        -------
        np.ndarray
            Feature array whose shape depends on the source type.
        """
        ...

    @property
    @abc.abstractmethod
    def num_channels(self) -> int:
        """Number of output channels (for 1-D sources) or tasks (for 2-D)."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


# =========================================================================
# 1-D input sources
# =========================================================================


class SequenceFeatureSource(GenomicFeatureSource):
    """One-hot encoded DNA sequence from a reference genome.

    Returns shape ``(4, L)`` where *L* = ``end - start``.
    Channels are ordered ``[A, C, G, T]`` (standard one-hot).

    When ``rc=True``, bases are complemented (A<->T, C<->G) and the
    sequence is reversed, using ``grelu.sequence.utils.reverse_complement``.

    Parameters
    ----------
    genome : str
        Reference genome assembly (default ``'hg38'``).
    """

    def __init__(self, genome: str = "hg38", *, name: str = "sequence"):
        super().__init__(name=name)
        self.genome = genome

    @property
    def num_channels(self) -> int:
        return 4

    def fetch(
        self, chrom: str, start: int, end: int, *, rc: bool = False
    ) -> np.ndarray:
        interval_df = pd.DataFrame({"chrom": [chrom], "start": [start], "end": [end]})
        seq = grelu.sequence.format.convert_input_type(
            interval_df, "indices", genome=self.genome
        )
        if rc:
            seq = grelu.sequence.utils.reverse_complement(seq, input_type="indices")
            arr = grelu.sequence.format.indices_to_one_hot(np.asarray(seq))[0]
        else:
            arr = grelu.sequence.format.indices_to_one_hot(cast(np.ndarray, seq))[0]
        return arr.numpy()  # (4, L)


class BigWigFeatureSource(GenomicFeatureSource):
    """Epigenomic signal tracks from bigwig files.

    Returns shape ``(C, L)`` where *C* is the number of bigwig files.

    **File format**: Standard binary bigWig (``.bw``) files containing
    genome-wide signal tracks (e.g. ChIP-seq CPM normalised pileups).
    These are read via ``grelu.io.bigwig.read_bigwig`` (which wraps
    ``pyBigWig``).  No text header — the format is indexed binary.

    Example file names::

        DLD1-H3K27me3_220204.cpm.bw
        DLD1-H3K4me1_220204.cpm.bw

    When ``rc=True``, the signal is flipped along the length axis
    (``[:, ::-1]``).

    Parameters
    ----------
    file_paths : str or list[str]
        Path(s) to ``.bw`` / ``.bigwig`` files.
    transforms : str or list[str], optional
        Per-channel transform name: ``'log'``, ``'sqrt'``, or ``'none'``.
    """

    _TRANSFORM_MAP: dict[str | None, Callable] = {
        "log": lambda x: np.log(x + 1),
        "sqrt": lambda x: np.sqrt(x),
        "none": lambda x: x,
        None: lambda x: x,
    }

    def __init__(
        self,
        file_paths: Union[str, list[str]],
        transforms: Optional[Union[str, list[str]]] = None,
        *,
        name: str = "bigwig",
    ):
        super().__init__(name=name)
        self.file_paths = (
            [file_paths] if isinstance(file_paths, str) else list(file_paths)
        )

        # Resolve transform callables
        if transforms is None:
            self._transforms: list[Callable] = [self._TRANSFORM_MAP[None]] * len(
                self.file_paths
            )
        else:
            if isinstance(transforms, str):
                transforms = [transforms]
            if len(transforms) == 1 and len(self.file_paths) > 1:
                transforms = transforms * len(self.file_paths)
            if len(transforms) != len(self.file_paths):
                raise ValueError("Provide one bigWig transform or one per input track")
            self._transforms = []
            for t in transforms:
                if t not in self._TRANSFORM_MAP:
                    raise ValueError(
                        f"Unknown bigwig transform: '{t}'. Options: 'log', 'sqrt', 'none'"
                    )
                self._transforms.append(self._TRANSFORM_MAP[t])

    @property
    def num_channels(self) -> int:
        return len(self.file_paths)

    def fetch(
        self, chrom: str, start: int, end: int, *, rc: bool = False
    ) -> np.ndarray:
        interval_df = pd.DataFrame({"chrom": [chrom], "start": [start], "end": [end]})
        bw_signal = grelu.io.bigwig.read_bigwig(
            interval_df, self.file_paths, aggfunc=None
        )[0]  # (C, L)
        for i, transform in enumerate(self._transforms):
            bw_signal[i] = transform(bw_signal[i])
        result = np.asarray(bw_signal, dtype=np.float32)
        if rc:
            result = result[:, ::-1].copy()
        return result


class CNVFeatureSource(GenomicFeatureSource):
    """ASCAT CNV copy-number track.

    Returns shape ``(1, L)`` — per-base copy number, optionally log-transformed.

    **File format** (ASCAT ``.seg.txt``): Tab-separated with a header row.
    Columns are ``GDC_Aliquot``, ``Chromosome``, ``Start``, ``End``,
    ``Copy_Number``, ``Major_Copy_Number``, ``Minor_Copy_Number``.

    Example rows::

        GDC_Aliquot  Chromosome  Start      End        Copy_Number  Major_Copy_Number  Minor_Copy_Number
        abc123...    chr1        3301765    30571567   2            1                  1
        abc123...    chr1        30571568   31355834   3            2                  1
        abc123...    chr1        31355835   50561034   2            1                  1

    When ``rc=True``, the track is flipped along the length axis
    (``[:, ::-1]``).

    Parameters
    ----------
    seg_file : str
        Path to ASCAT ``.seg.txt`` file.
    log_transform : bool
        Apply ``log2(CN / 2 + 1)`` to centre diploid at ~1 (default ``True``).
    """

    def __init__(
        self,
        seg_file: str,
        log_transform: bool = True,
        *,
        name: str = "cnv",
    ):
        super().__init__(name=name)
        self.seg_file = seg_file
        self.log_transform = log_transform
        self._cnv_df = load_cnv_segments(seg_file)

    @property
    def num_channels(self) -> int:
        return 1

    def fetch(
        self, chrom: str, start: int, end: int, *, rc: bool = False
    ) -> np.ndarray:
        track = get_cnv_track(self._cnv_df, chrom, start, end)  # (L,)
        if self.log_transform:
            track = np.log2(track / 2.0 + 1.0)
        result = track.astype(np.float32).reshape(1, -1)  # (1, L)
        if rc:
            result = result[:, ::-1].copy()
        return result


class OrcaAuxFeatureSource(GenomicFeatureSource):
    """Orca auxiliary 1-D binary features from a sorted BED file.

    Returns shape ``(C, L)`` where *C* is the number of distinct features.

    **BED file format**: bgzipped, tab-separated, **no header**, 4 columns:
    ``chrom``, ``start``, ``end``, ``feature_name``.

    Example rows (from ``hff.hg38.bed.sorted.gz``)::

        chr1    10028   10376   E055-H3K27ac.narrowPeak.hg38
        chr1    10028   10249   E055-H3K4me1.narrowPeak.hg38
        chr1    10084   10249   E055-H3K36me3.narrowPeak.hg38

    **Features file format**: plain text, one feature name per line.

    Example rows (from ``hff.hg38.bed.sorted.features``)::

        E055-DNase.hotspot.all.peaks.v2.bed.hg38
        E055-H3K27ac.narrowPeak.hg38
        E055-H3K27me3.narrowPeak.hg38

    When ``rc=True``, the binary feature tracks are flipped along the
    length axis (``[:, ::-1]``).

    Parameters
    ----------
    bed_file : str
        Path to a sorted, bgzipped BED file (columns: chr, start, end, feature_name).
    features_file : str
        Path to a text file listing feature names (one per line).
    """

    def __init__(
        self,
        bed_file: str,
        features_file: str,
        *,
        name: str = "orca_aux",
    ):
        super().__init__(name=name)
        self.bed_file = bed_file
        self.features_file = features_file

        self._features: list[str] = np.loadtxt(features_file, dtype=str).tolist()
        df = pd.read_csv(
            bed_file,
            sep="\t",
            header=None,
            usecols=[0, 1, 2, 3],
            names=["Chromosome", "Start", "End", "Feature"],
        )
        df = df[df["Feature"].isin(self._features)]
        self._pr = pr.PyRanges(df)
        logger.info(
            "OrcaAux: loaded %d intervals for %d features", len(df), len(self._features)
        )

    @property
    def num_channels(self) -> int:
        return len(self._features)

    def fetch(
        self, chrom: str, start: int, end: int, *, rc: bool = False
    ) -> np.ndarray:
        L = end - start
        aux_track = np.zeros((len(self._features), L), dtype=np.float32)

        query_df = pd.DataFrame({"Chromosome": [chrom], "Start": [start], "End": [end]})
        query_pr = pr.PyRanges(query_df)
        intersected = query_pr.join(self._pr).df

        if not intersected.empty:
            feature_idx_map = {feat: i for i, feat in enumerate(self._features)}
            intersected["feat_idx"] = intersected["Feature"].map(feature_idx_map)
            valid_overlaps = intersected.dropna(subset=["feat_idx"])

            for _, row in valid_overlaps.iterrows():
                f_idx = int(row["feat_idx"])
                s = max(0, int(row["Start_b"]) - start)
                e = min(L, int(row["End_b"]) - start)
                if s < e:
                    aux_track[f_idx, s:e] = 1.0

        if rc:
            aux_track = aux_track[:, ::-1].copy()
        return aux_track


# =========================================================================
# 2-D target sources
# =========================================================================


class CoolFeatureSource(GenomicFeatureSource):
    """Contact matrix from cool/mcool files with configurable normalization.

    Returns shape ``(T, N, N)`` where *T* is the number of cool files and
    *N* = region_length / resolution.

    **File format**: Binary ``.cool`` (single-resolution) or ``.mcool``
    (multi-resolution) files storing Hi-C / Micro-C / HiChIP contact
    matrices.  These are read via the ``cooler`` library.  The underlying
    storage is HDF5 with a sparse bin-pair representation:

    .. code-block:: text

        # Conceptual structure of a .cool file (HDF5 groups):
        /bins/chrom     /bins/start     /bins/end
        /pixels/bin1_id /pixels/bin2_id /pixels/count

    For ``.mcool``, resolutions are stored under ``::resolutions/<res>``.

    When ``rc=True``, both spatial axes of the contact matrix are flipped
    (``[:, ::-1, ::-1]``), which is equivalent to reversing the genomic
    region for a symmetric matrix.

    Parameters
    ----------
    file_paths : str or list[str]
        Path(s) to ``.cool`` or ``.mcool`` files.
    resolution : int, optional
        Bin resolution (required for ``.mcool``).
    normalization : str
        ``'log2'``, ``'akita'``, ``'orca'``, or ``'corigami'``.
    balance : bool
        Use ICE-balanced matrix for ``log2`` normalization (default ``False``).
    akita_clip : float or None
        Symmetric bound for Akita log(O/E) values.
    orca_expected_npy : str or list[str], optional
        Pre-computed expected-values ``.npy`` for Orca pipeline.
    orca_downsample_to : int, optional
        Block-average target dimension for Orca.
    corigami_output_size : int, optional
        Resized square target dimension for C.Origami preprocessing.
    crop_size : int
        Bins to crop from each matrix edge (default ``0``).
    min_clip, max_clip : float, optional
        Value clipping bounds applied after normalization.
    """

    VALID_NORMALIZATIONS = ("log2", "akita", "orca", "corigami")

    def __init__(
        self,
        file_paths: Union[str, list[str]],
        resolution: Optional[int] = None,
        normalization: str = "log2",
        balance: bool = False,
        akita_clip: Optional[float] = 2.0,
        orca_expected_npy: Optional[Union[str, list[str]]] = None,
        orca_downsample_to: Optional[int] = None,
        corigami_output_size: Optional[int] = None,
        crop_size: int = 0,
        min_clip: Optional[float] = None,
        max_clip: Optional[float] = None,
        *,
        name: str = "cool",
    ):
        super().__init__(name=name)

        if normalization not in self.VALID_NORMALIZATIONS:
            raise ValueError(
                f"Unknown normalization: '{normalization}'. "
                f"Options: {self.VALID_NORMALIZATIONS}"
            )
        if normalization == "orca" and orca_expected_npy is None:
            raise ValueError(
                "orca_expected_npy must be specified when normalization='orca'"
            )
        if normalization == "corigami" and corigami_output_size is None:
            raise ValueError(
                "corigami_output_size must be specified when "
                "normalization='corigami'"
            )

        self.normalization = normalization
        self.balance = balance
        self.akita_clip = akita_clip
        self.orca_downsample_to = orca_downsample_to
        self.corigami_output_size = corigami_output_size
        self.crop_size = crop_size
        self.min_clip = min_clip
        self.max_clip = max_clip

        # Open cooler objects
        paths = [file_paths] if isinstance(file_paths, str) else list(file_paths)
        self._resolution = resolution
        self._coolers: list[cooler.Cooler] = []
        for path in paths:
            if path.endswith(".mcool"):
                if resolution is None:
                    raise ValueError("Resolution must be specified for mcool files.")
                self._coolers.append(cooler.Cooler(f"{path}::resolutions/{resolution}"))
            else:
                clr = cooler.Cooler(path)
                self._coolers.append(clr)
                self._resolution = int(clr.info["bin-size"])

        # Resolve orca expected npy
        if orca_expected_npy is not None:
            if isinstance(orca_expected_npy, str):
                self._orca_expected = [orca_expected_npy] * len(self._coolers)
            else:
                self._orca_expected = list(orca_expected_npy)
            if len(self._orca_expected) != len(self._coolers):
                raise ValueError(
                    f"orca_expected_npy length ({len(self._orca_expected)}) "
                    f"must match cool_files length ({len(self._coolers)})"
                )
        else:
            self._orca_expected = None

    @property
    def resolution(self) -> int:
        assert self._resolution is not None
        return self._resolution

    @property
    def num_channels(self) -> int:
        """Number of cool files (tasks)."""
        return len(self._coolers)

    @property
    def coolers(self) -> list[cooler.Cooler]:
        """Underlying cooler objects (for random sampling, chrom detection, etc.)."""
        return self._coolers

    def fetch(
        self, chrom: str, start: int, end: int, *, rc: bool = False
    ) -> np.ndarray:
        """Fetch normalised contact matrices.

        Returns
        -------
        np.ndarray
            Shape ``(T, N, N)`` after optional cropping and clipping.
        """
        region = f"{chrom}:{start}-{end}"
        dat = []

        for i, clr in enumerate(self._coolers):
            if self.normalization == "log2":
                matrix = normalize_log2(clr, region, balance=self.balance)
            elif self.normalization == "akita":
                matrix = normalize_akita(clr, region, clip=self.akita_clip)
            elif self.normalization == "orca":
                matrix = normalize_orca(
                    clr,
                    region,
                    expected_npy=self._orca_expected[i],
                    downsample_to=self.orca_downsample_to,
                )
            elif self.normalization == "corigami":
                assert self.corigami_output_size is not None
                matrix = normalize_corigami(
                    clr,
                    region,
                    output_size=self.corigami_output_size,
                )
            dat.append(matrix)

        # Crop edges
        if self.crop_size > 0:
            c = self.crop_size
            dat = [d[c:-c, c:-c] for d in dat]

        result = np.stack(dat)

        # Value clipping
        if self.max_clip is not None:
            result = np.clip(result, a_min=None, a_max=self.max_clip)
        if self.min_clip is not None:
            result = np.clip(result, a_min=self.min_clip, a_max=None)

        if rc:
            result = result[:, ::-1, ::-1].copy()

        return result


class InterCoolFeatureSource(GenomicFeatureSource):
    """Inter-chromosomal contact matrix from cool/mcool files.

    Returns shape ``(T, N, N)`` where *T* is the number of cool files and
    *N* = region_length / resolution.

    Unlike :class:`CoolFeatureSource`, this source fetches the **off-diagonal
    block** of the genome-wide contact matrix corresponding to the interaction
    between two different genomic regions (typically on different chromosomes).

    Uses simple ``log2(counts + 1)`` normalization (no diagonal O/E).

    Parameters
    ----------
    file_paths : str or list[str]
        Path(s) to ``.cool`` or ``.mcool`` files.
    resolution : int
        Bin resolution in bp (required for ``.mcool``).
    crop_size : int
        Bins to crop from each matrix edge (default ``0``).
    min_clip, max_clip : float, optional
        Value clipping bounds applied after normalization.
    """

    def __init__(
        self,
        file_paths: Union[str, list[str]],
        resolution: int,
        crop_size: int = 0,
        min_clip: Optional[float] = None,
        max_clip: Optional[float] = None,
        *,
        name: str = "inter_cool",
    ):
        super().__init__(name=name)
        self.crop_size = crop_size
        self.min_clip = min_clip
        self.max_clip = max_clip

        paths = [file_paths] if isinstance(file_paths, str) else list(file_paths)
        self._resolution = resolution
        self._coolers: list[cooler.Cooler] = []
        for path in paths:
            if path.endswith(".mcool"):
                self._coolers.append(
                    cooler.Cooler(f"{path}::resolutions/{resolution}")
                )
            else:
                self._coolers.append(cooler.Cooler(path))
                self._resolution = int(self._coolers[-1].info["bin-size"])

        # Detect chromosome naming convention
        cool_chroms = self._coolers[0].chroms()[:]["name"].tolist()
        self._cool_has_chr_prefix = any(c.startswith("chr") for c in cool_chroms)

    @property
    def resolution(self) -> int:
        return self._resolution

    @property
    def num_channels(self) -> int:
        return len(self._coolers)

    @property
    def coolers(self) -> list[cooler.Cooler]:
        return self._coolers

    def _to_cool_chrom(self, chrom: str) -> str:
        """Convert internal 'chr'-prefixed name to the cooler's convention."""
        chrom = str(chrom)
        if self._cool_has_chr_prefix:
            if not chrom.startswith("chr"):
                return f"chr{chrom}"
            return chrom
        else:
            if chrom.startswith("chr"):
                return chrom[3:]
            return chrom

    def fetch(
        self,
        chrom1: str,
        start1: int,
        end1: int,
        chrom2: str,
        start2: int,
        end2: int,
        *,
        rc: bool = False,
    ) -> np.ndarray:
        """Fetch inter-chromosomal contact matrix.

        Parameters
        ----------
        chrom1, start1, end1 : str, int, int
            First genomic region.
        chrom2, start2, end2 : str, int, int
            Second genomic region.
        rc : bool
            Unused for inter-chromosomal (kept for API consistency).

        Returns
        -------
        np.ndarray
            Shape ``(T, N, N)`` after optional cropping and clipping.
        """
        cool_chrom1 = self._to_cool_chrom(chrom1)
        cool_chrom2 = self._to_cool_chrom(chrom2)
        region1 = f"{cool_chrom1}:{start1}-{end1}"
        region2 = f"{cool_chrom2}:{start2}-{end2}"

        # Expected number of bins (model chunk count)
        n1 = (end1 - start1) // self._resolution
        n2 = (end2 - start2) // self._resolution

        dat = []
        for clr in self._coolers:
            matrix = clr.matrix(balance=False).fetch(region1, region2)
            # Crop to expected dimensions (cooler may return extra bins
            # at chromosome boundaries)
            matrix = matrix[:n1, :n2]
            matrix = np.log2(matrix + 1).astype(np.float32)
            dat.append(matrix)

        # Crop edges
        if self.crop_size > 0:
            c = self.crop_size
            dat = [d[c:-c, c:-c] for d in dat]

        result = np.stack(dat)

        # Value clipping
        if self.max_clip is not None:
            result = np.clip(result, a_min=None, a_max=self.max_clip)
        if self.min_clip is not None:
            result = np.clip(result, a_min=self.min_clip, a_max=None)

        return result
