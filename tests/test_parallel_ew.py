"""Line-level multiprocessing preserves all seeded EW measurement outputs."""
from __future__ import annotations

import struct
from dataclasses import fields, is_dataclass
from unittest.mock import patch

import numpy as np
import pytest

from species.ew import measure_equivalent_widths
from tests.test_reproducible_mc import _line_spectrum


def _byte_payload(value):
    """Compare numeric bytes, independent of pickle's object-identity memo."""
    if is_dataclass(value):
        return tuple((f.name, _byte_payload(getattr(value, f.name))) for f in fields(value))
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, np.generic):
        return (value.dtype.str, value.tobytes())
    if isinstance(value, float):
        return struct.pack("!d", value)
    if isinstance(value, (tuple, list)):
        return tuple(_byte_payload(v) for v in value)
    return value


@pytest.fixture
def small_line_sample(tmp_path):
    wave, flux = _line_spectrum()
    # Reuse the seeded spectrum fixture for two separated absorption lines.
    lines = tmp_path / "lines.dat"
    lines.write_text(" WL Excit loggf Elm_Ion lt\n------\n"
                     "6013.0 4.0 -1.0 FeI 26.0\n"
                     "7000.0 4.0 -1.0 FeI 26.0\n"
                     "6003.0 4.0 -1.0 FeI 26.0\n")
    return wave, flux, lines


@pytest.mark.parametrize("echelle", [False, True])
def test_parallel_ew_is_byte_identical_to_serial(small_line_sample, echelle):
    wave, flux, lines = small_line_sample
    if echelle:
        wave = np.stack([wave, wave + 10])
        flux = np.stack([flux, flux])
        snr = np.array([60.0, 60.0])
    else:
        wave = np.concatenate([wave, wave + 10])
        flux = np.concatenate([flux, flux])
        snr = 60.0
    serial = measure_equivalent_widths(wave, flux, snr, lines,
                                       resolution=115000.0, n_workers=1)
    parallel = measure_equivalent_widths(wave, flux, snr, lines,
                                         resolution=115000.0, n_workers=2)
    assert [r.wavelength for r in serial] == [6013.0, 7000.0, 6003.0]
    assert serial[0].is_valid and serial[2].is_valid
    assert not serial[1].is_valid
    assert _byte_payload(serial) == _byte_payload(parallel)


@pytest.mark.parametrize("workers", [0, -1])
def test_invalid_ew_worker_count(small_line_sample, workers):
    wave, flux, lines = small_line_sample
    with pytest.raises(ValueError, match="n_workers"):
        measure_equivalent_widths(wave, flux, 60.0, lines, n_workers=workers)


def test_default_workers_are_capped_at_eight(tmp_path):
    wave, flux = _line_spectrum()
    lines = tmp_path / "many.dat"
    lines.write_text(" WL Excit loggf Elm_Ion lt\n------\n" +
                     "6003.0 4.0 -1.0 FeI 26.0\n" * 9)
    with patch("species.ew.os.cpu_count", return_value=64), \
         patch("species.ew.ProcessPoolExecutor") as pool:
        pool.return_value.__enter__.return_value.map.return_value = []
        measure_equivalent_widths(wave, flux, 60.0, lines)
    pool.assert_called_once_with(max_workers=8)
