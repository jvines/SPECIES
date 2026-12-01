"""Coarse-then-fine CCF equivalence and fallback guards (perf item 6)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PyAstronomy import pyasl

from species.ccf import C_KMS, cross_correlate, normalize_for_ccf
from species.spectrum import Spectrum

MASK_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "species"
    / "data"
    / "masks"
    / "G2.mas"
)


def _synthetic_g2_spectrum(
    components: list[tuple[float, float]],
    *,
    sigma_kms: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a normalized 1D absorption spectrum from G2 mask lines.

    ``components`` is a list of ``(rv_kms, relative_depth)`` pairs.
    """
    lines1, lines2, weights = np.genfromtxt(MASK_PATH, dtype=None, unpack=True)
    sel = (lines1 > 5020.0) & (lines2 < 6230.0) & (weights > 0.3)
    centers = 0.5 * (lines1[sel] + lines2[sel])[::5]
    line_w = weights[sel][::5]

    wave = np.arange(5000.0, 6250.0, 0.02)
    flux = np.ones_like(wave)
    for rv_kms, depth_scale in components:
        obs_c = centers * (1.0 + rv_kms / C_KMS)
        sig_lam = obs_c * (sigma_kms / C_KMS)
        for c, w, s in zip(obs_c, line_w, sig_lam):
            flux -= 0.4 * depth_scale * w * np.exp(-0.5 * ((wave - c) / s) ** 2)
    return wave, flux


def _find_repo_spectrum() -> Path | None:
    env = os.environ.get("SPECIES_SUN_FITS")
    if env and Path(env).exists():
        return Path(env)
    for rel in ("Spectra/sun01_harps.fits", "Spectra/sun01_harps_res.fits"):
        p = Path(rel)
        if p.exists():
            return p
    return None


@pytest.mark.parametrize("true_rv", [0.0, -47.32, 113.67])
def test_coarse_fine_matches_full_grid_synthetic(monkeypatch, true_rv):
    wave, flux = _synthetic_g2_spectrum([(true_rv, 1.0)])
    flux_norm = normalize_for_ccf(wave, flux)

    calls: list[tuple[float, float, float]] = []
    orig = pyasl.crosscorrRV

    def spy(w, f, tw, tf, rvmin, rvmax, drv, **kwargs):
        calls.append((float(rvmin), float(rvmax), float(drv)))
        return orig(w, f, tw, tf, rvmin, rvmax, drv, **kwargs)

    monkeypatch.setattr(pyasl, "crosscorrRV", spy)

    fast = cross_correlate(wave, flux_norm, MASK_PATH)
    assert len(calls) == 2
    assert calls[0] == (-200.0, 200.0, 1.0)
    assert calls[1][2] == 0.05
    assert calls[1][1] - calls[1][0] <= 30.0 + 1e-9

    calls.clear()
    full = cross_correlate(wave, flux_norm, MASK_PATH, full_grid=True)
    assert calls == [(-200.0, 200.0, 0.05)]

    assert abs(fast.rv - full.rv) < 0.05
    assert abs(fast.rv - true_rv) < 0.05
    assert len(fast.ccf_velocities) < len(full.ccf_velocities)


def test_to_rest_frame_matches_full_grid_synthetic():
    true_rv = -23.45
    wave, flux = _synthetic_g2_spectrum([(true_rv, 1.0)])
    spec = Spectrum.from_arrays(wave, flux, snr=100.0, instrument="HARPS", star_name="syn")

    fast = spec.to_rest_frame(MASK_PATH)
    full = spec.to_rest_frame(MASK_PATH, full_grid=True)

    assert fast.rv is not None and full.rv is not None
    assert abs(fast.rv - full.rv) < 0.05


def test_repo_test_spectrum_matches_full_grid():
    fits_path = _find_repo_spectrum()
    if fits_path is None:
        pytest.skip("No repo test spectrum (SPECIES_SUN_FITS / Spectra/sun01_harps.fits)")

    spec = Spectrum.from_fits(fits_path, instrument="HARPS")
    fast = spec.to_rest_frame(MASK_PATH)
    full = spec.to_rest_frame(MASK_PATH, full_grid=True)

    assert fast.rv is not None and full.rv is not None
    assert abs(fast.rv - full.rv) < 0.05


def test_double_peaked_ccf_triggers_fallback(monkeypatch):
    # Two well-separated components within 10% in depth trigger the coarse guard.
    wave, flux = _synthetic_g2_spectrum([(-40.0, 1.0), (35.0, 0.98)])
    flux_norm = normalize_for_ccf(wave, flux)

    calls: list[tuple[float, float, float]] = []
    orig = pyasl.crosscorrRV

    def spy(w, f, tw, tf, rvmin, rvmax, drv, **kwargs):
        calls.append((float(rvmin), float(rvmax), float(drv)))
        return orig(w, f, tw, tf, rvmin, rvmax, drv, **kwargs)

    monkeypatch.setattr(pyasl, "crosscorrRV", spy)

    res = cross_correlate(wave, flux_norm, MASK_PATH)
    assert calls == [(-200.0, 200.0, 1.0), (-200.0, 200.0, 0.05)]

    calls.clear()
    full = cross_correlate(wave, flux_norm, MASK_PATH, full_grid=True)
    assert len(res.ccf_velocities) == len(full.ccf_velocities)
    assert res.rv == pytest.approx(full.rv, abs=1e-12)


def test_fine_edge_peak_triggers_fallback(monkeypatch):
    wave = np.arange(5000.0, 6250.0, 0.5)
    flux = np.zeros_like(wave)

    calls: list[tuple[float, float, float]] = []

    def fake_crosscorr(w, f, tw, tf, rvmin, rvmax, drv, **kwargs):
        calls.append((float(rvmin), float(rvmax), float(drv)))
        grid = np.arange(rvmin, rvmax, drv)
        if drv == 1.0:
            # Single clean coarse peak at 0 km/s.
            cc = -np.exp(-0.5 * (grid / 2.0) ** 2)
            return grid, cc
        if rvmin > -200.0 or rvmax < 200.0:
            # Fine window minimum lies on the left edge (index 0).
            cc = np.linspace(-1.0, 0.0, grid.size)
            return grid, cc
        # Full fine-grid fallback has true peak at +50 km/s.
        cc = -np.exp(-0.5 * ((grid - 50.0) / 2.5) ** 2)
        return grid, cc

    monkeypatch.setattr(pyasl, "crosscorrRV", fake_crosscorr)

    res = cross_correlate(wave, flux, MASK_PATH)
    assert len(calls) == 3
    assert calls[0] == (-200.0, 200.0, 1.0)
    assert calls[1][2] == 0.05
    assert calls[2] == (-200.0, 200.0, 0.05)
    assert res.rv == pytest.approx(50.0, abs=0.05)
