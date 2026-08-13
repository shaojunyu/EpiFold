"""
epifold.data — Data loading, normalization, and dataset utilities for EpiFold.

This package provides:

- **Feature sources** — Unified abstraction for genomic data I/O.  Each source
  knows how to load a specific file format and extract features for an
  arbitrary genomic interval:

  - :class:`GenomicFeatureSource` — abstract base class
  - :class:`SequenceFeatureSource` — one-hot DNA sequence
  - :class:`BigWigFeatureSource` — bigwig signal tracks
  - :class:`CNVFeatureSource` — ASCAT CNV copy-number tracks
  - :class:`OrcaAuxFeatureSource` — Orca auxiliary BED features
  - :class:`CoolFeatureSource` — Hi-C/HiChIP contact matrices from cool/mcool
  - :class:`InterCoolFeatureSource` — inter-chromosomal contact matrices

- :class:`ChromatinInteractionDataset`: A PyTorch ``Dataset`` that composes
  feature sources into training samples with stochastic augmentation.

- :class:`InterChromDataset`: A PyTorch ``Dataset`` for **inter-chromosomal**
  interaction prediction with chromosome-pair-based train/val/test splits.

- Normalization functions for contact matrices:
  - :func:`normalize_log2` — simple log2(x + 1)
  - :func:`normalize_akita` — local observed/expected (Fudenberg et al. 2020)
  - :func:`normalize_orca` — global observed/expected (Zhou 2022)
  - :func:`normalize_corigami` — released C.Origami target preprocessing

- CNV utilities:
  - :func:`load_cnv_segments` — load ASCAT CNV segment files
  - :func:`get_cnv_track` — generate per-base copy-number tracks
"""

from epifold.data.sources import (
    GenomicFeatureSource,
    SequenceFeatureSource,
    BigWigFeatureSource,
    CNVFeatureSource,
    OrcaAuxFeatureSource,
    CoolFeatureSource,
    InterCoolFeatureSource,
)
from epifold.data.dataset import ChromatinInteractionDataset, InterChromDataset
from epifold.data.normalization import (
    normalize_log2,
    normalize_akita,
    normalize_orca,
    normalize_corigami,
)
from epifold.data.cnv_utils import load_cnv_segments, get_cnv_track

__all__ = [
    # Feature sources
    "GenomicFeatureSource",
    "SequenceFeatureSource",
    "BigWigFeatureSource",
    "CNVFeatureSource",
    "OrcaAuxFeatureSource",
    "CoolFeatureSource",
    "InterCoolFeatureSource",
    # Dataset
    "ChromatinInteractionDataset",
    "InterChromDataset",
    # Normalization
    "normalize_log2",
    "normalize_akita",
    "normalize_orca",
    "normalize_corigami",
    # CNV utilities
    "load_cnv_segments",
    "get_cnv_track",
]
