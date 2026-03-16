"""
Test script for ChromatinInteractionDataset.

Tests cover:
  1. Fixed-interval mode (basic construction + __getitem__)
  2. Random-interval mode
  3. Stochastic augmentation (RC and shift)
  4. Multi-task (multiple cool files)
  5. Orca normalization
  6. Akita normalization
  7. fetch_region
  8. Target clipping
  9. Prediction mode

Usage:
    conda activate epifold
    python tests/test_dataset.py
"""

import sys
import logging
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "src")

from epifold.data.dataset import ChromatinInteractionDataset

logging.basicConfig(level=logging.INFO, format="%(name)s - %(levelname)s - %(message)s")

# ---------------------------------------------------------------------------
# Test data paths
# ---------------------------------------------------------------------------
DATA_DIR = "tmp/orca/data/resources"
MCOOL_FILE = f"{DATA_DIR}/4DNFI9GMP2J8.rebinned.mcool"
MCOOL_FILE_2 = f"{DATA_DIR}/4DNFI643OYP9.rebinned.mcool"
ORCA_EXPECTED = f"{DATA_DIR}/4DNFI9GMP2J8.rebinned.mcool.expected.res4000.npy"
ORCA_EXPECTED_2 = f"{DATA_DIR}/4DNFI643OYP9.rebinned.mcool.expected.res4000.npy"
RESOLUTION = 4000

# Small test intervals (250 bins = 1 Mb at 4kb resolution)
N_BINS = 250
WINDOW_BP = N_BINS * RESOLUTION  # 1_000_000

TEST_INTERVALS = pd.DataFrame({
    "chrom": ["chr1", "chr2", "chr3"],
    "start": [0, 4_000_000, 8_000_000],
    "end":   [WINDOW_BP, 4_000_000 + WINDOW_BP, 8_000_000 + WINDOW_BP],
})

passed = 0
failed = 0


def run_test(name, func):
    """Run a single test and print result."""
    global passed, failed
    try:
        func()
        print(f"  ✓ {name}")
        passed += 1
    except Exception as e:
        print(f"  ✗ {name}: {e}")
        failed += 1


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_fixed_interval_log2():
    """Fixed-interval mode with log2 normalization."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
    )
    assert len(ds) == 3, f"Expected len=3, got {len(ds)}"

    seq, label = ds[0]
    assert seq.dim() == 2, f"Expected 2D input, got {seq.dim()}D"
    assert seq.shape[0] == 4, f"Expected 4 channels (one-hot), got {seq.shape[0]}"
    assert seq.shape[1] == WINDOW_BP, f"Expected L={WINDOW_BP}, got {seq.shape[1]}"
    assert label.dim() == 3, f"Expected 3D target (T, N, N), got {label.dim()}D"
    assert label.shape[1] == label.shape[2] == N_BINS, f"Expected {N_BINS}x{N_BINS} matrix"
    assert not torch.isnan(seq).any(), "Input contains NaN"


def test_fixed_interval_akita():
    """Fixed-interval mode with Akita normalization."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="akita",
        diagonal_offset=2,
        akita_clip=2.0,
    )
    seq, label = ds[0]
    # Akita clips to [-2, 2]
    assert label.max() <= 2.0 + 1e-6, f"Akita clip violated: max={label.max()}"
    assert label.min() >= -2.0 - 1e-6, f"Akita clip violated: min={label.min()}"


def test_fixed_interval_orca():
    """Fixed-interval mode with Orca normalization."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="orca",
        orca_expected_npy=ORCA_EXPECTED,
    )
    seq, label = ds[0]
    assert label.dim() == 3, f"Expected 3D target, got {label.dim()}D"
    assert not torch.isnan(label).any(), "Orca target contains NaN"


def test_orca_with_downsample():
    """Orca normalization with downsampling."""
    target_dim = 50
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="orca",
        orca_expected_npy=ORCA_EXPECTED,
        orca_downsample_to=target_dim,
    )
    seq, label = ds[0]
    assert label.shape[1] == target_dim, f"Expected {target_dim}, got {label.shape[1]}"
    assert label.shape[2] == target_dim, f"Expected {target_dim}, got {label.shape[2]}"


def test_multi_task():
    """Multiple cool files (multi-task)."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=[MCOOL_FILE, MCOOL_FILE_2],
        resolution=RESOLUTION,
        target_normalization="log2",
    )
    seq, label = ds[0]
    assert label.shape[0] == 2, f"Expected 2 tasks, got {label.shape[0]}"


def test_random_mode():
    """Random-interval mode."""
    ds = ChromatinInteractionDataset(
        intervals=None,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
        random_samples_per_epoch=5,
        random_window_bins=N_BINS,
        random_nan_ratio_threshold=0.2,
    )
    assert len(ds) == 5, f"Expected len=5, got {len(ds)}"

    seq, label = ds[0]
    assert seq.shape[0] == 4
    assert label.dim() == 3


def test_augmentation_rc():
    """RC augmentation with rc_prob=1.0 should always flip."""
    ds_no_rc = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
        rc_prob=0.0,
    )
    ds_rc = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
        rc_prob=1.0,
    )
    seq_orig, label_orig = ds_no_rc[0]
    seq_rc, label_rc = ds_rc[0]

    # RC sequences should differ
    assert not torch.equal(seq_orig, seq_rc), "RC sequence should differ from original"
    # RC target should be flipped
    label_orig_flipped = torch.flip(label_orig, dims=[1, 2])
    assert torch.allclose(label_rc, label_orig_flipped, atol=1e-5), \
        "RC target should be the flipped original"


def test_augmentation_shift():
    """Shift augmentation with shift_prob=1.0 should shift coordinates."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
        shift_prob=1.0,
        max_seq_shift=100,
    )
    # Run a few samples — should not crash
    for i in range(len(ds)):
        seq, label = ds[i]
        assert seq.shape[0] == 4
        assert not torch.isnan(seq).any()


def test_target_clipping():
    """Target min/max clipping."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
        target_min_clip=-1.0,
        target_max_clip=5.0,
    )
    seq, label = ds[0]
    assert label.min() >= -1.0 - 1e-6, f"Min clip violated: {label.min()}"
    assert label.max() <= 5.0 + 1e-6, f"Max clip violated: {label.max()}"


def test_target_crop():
    """Target cropping."""
    crop = 10
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
        target_crop_size=crop,
    )
    seq, label = ds[0]
    expected_size = N_BINS - 2 * crop
    assert label.shape[1] == expected_size, f"Expected {expected_size}, got {label.shape[1]}"
    assert label.shape[2] == expected_size, f"Expected {expected_size}, got {label.shape[2]}"


def test_prediction_mode():
    """Prediction mode returns only input."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
    )
    ds.prediction_mode = True
    result = ds[0]
    assert isinstance(result, torch.Tensor), "Prediction mode should return a single tensor"
    assert result.shape[0] == 4, "Should have 4 channels"


def test_fetch_region():
    """Direct fetch_region call."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
    )
    result = ds.fetch_region("chr1:0-1000000")
    assert isinstance(result, np.ndarray)
    assert result.ndim == 3, f"Expected 3D (T, N, N), got {result.ndim}D"
    assert result.shape[1] == result.shape[2] == N_BINS


def test_invalid_normalization():
    """Invalid normalization should raise ValueError."""
    try:
        ChromatinInteractionDataset(
            intervals=TEST_INTERVALS,
            cool_files=MCOOL_FILE,
            resolution=RESOLUTION,
            target_normalization="invalid",
        )
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_invalid_genome():
    """Invalid genome should raise ValueError."""
    try:
        ChromatinInteractionDataset(
            intervals=TEST_INTERVALS,
            cool_files=MCOOL_FILE,
            resolution=RESOLUTION,
            genome="mm10",
        )
        assert False, "Should have raised ValueError"
    except ValueError:
        pass


def test_augmentation_dict_keys():
    """_apply_stochastic_augmentation returns correct dict keys."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
        rc_prob=0.5,
        shift_prob=0.5,
        max_seq_shift=100,
    )
    aug = ds._apply_stochastic_augmentation("chr1", 1_000_000, 2_000_000)
    assert "new_start" in aug
    assert "new_end" in aug
    assert "apply_rc" in aug
    assert "shift" in aug
    assert isinstance(aug["apply_rc"], (bool, np.bool_))
    assert aug["new_start"] >= 0
    assert aug["new_end"] <= 248_956_422  # chr1 size


def test_shift_clamping():
    """Shift should be clamped to chromosome bounds."""
    ds = ChromatinInteractionDataset(
        intervals=TEST_INTERVALS,
        cool_files=MCOOL_FILE,
        resolution=RESOLUTION,
        target_normalization="log2",
        shift_prob=1.0,
        max_seq_shift=10_000_000,  # very large shift
    )
    # Test near chromosome start — shift should be clamped so new_start >= 0
    for _ in range(20):
        aug = ds._apply_stochastic_augmentation("chr1", 0, WINDOW_BP)
        assert aug["new_start"] >= 0, f"new_start < 0: {aug['new_start']}"
        assert aug["new_end"] <= 248_956_422, f"new_end exceeds chr1 size"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("ChromatinInteractionDataset Test Suite")
    print("=" * 60)

    tests = [
        ("Fixed-interval mode (log2)", test_fixed_interval_log2),
        ("Fixed-interval mode (akita)", test_fixed_interval_akita),
        ("Fixed-interval mode (orca)", test_fixed_interval_orca),
        ("Orca with downsampling", test_orca_with_downsample),
        ("Multi-task (2 cool files)", test_multi_task),
        ("Random-interval mode", test_random_mode),
        ("Augmentation: RC", test_augmentation_rc),
        ("Augmentation: shift", test_augmentation_shift),
        ("Target clipping", test_target_clipping),
        ("Target cropping", test_target_crop),
        ("Prediction mode", test_prediction_mode),
        ("fetch_region", test_fetch_region),
        ("Invalid normalization", test_invalid_normalization),
        ("Invalid genome", test_invalid_genome),
        ("Augmentation dict keys", test_augmentation_dict_keys),
        ("Shift clamping", test_shift_clamping),
    ]

    for name, func in tests:
        run_test(name, func)

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {passed + failed} total")
    print("=" * 60)

    sys.exit(1 if failed else 0)
