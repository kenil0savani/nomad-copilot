"""The autoencoder validation rows must represent all devices."""
import numpy as np
import pytest

from nomad_copilot.features import validation_mask


def test_validation_covers_every_device():
    """Rows are ordered by device; sizes are like the real train split (device 2 is small)."""
    sizes = [27429, 9179, 24428, 112598, 37868]
    device = np.repeat(np.arange(1, 6), sizes)
    val = validation_mask(len(device), 0.15)
    assert abs(val.mean() - 0.15) < 0.01
    for dev in range(1, 6):
        assert 0.10 < val[device == dev].mean() < 0.20


@pytest.mark.parametrize("n", [100, 777, 5000])
def test_validation_also_works_on_small_data(n):
    val = validation_mask(n, 0.15)
    assert abs(val.mean() - 0.15) < 0.05


def test_validation_uses_whole_blocks():
    """Few borders between train and validation rows, so few near-copies on both sides."""
    val = validation_mask(100_000, 0.15)
    assert np.count_nonzero(np.diff(val.astype(int))) <= 2 * 30
