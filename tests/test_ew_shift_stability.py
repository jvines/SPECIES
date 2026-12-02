"""EWs must not jump when the input spectrum moves by a few m/s.

A rest-frame correction that differs by 0.005 km/s (e.g. a better CCF) left the
median EW unchanged at the 1e-5 mA level, but some lines moved by tens of mA
and some flipped between valid and rejected (HD 32564, SPECIES 4.5.0):

  HARPS    Fe I 6393.61  144.7 -> 113.4 mA
  HARPS         5552.69  spread of 80 mA over four sub-0.01 km/s shifts
  HARPS         5587.58  rejected at 0 km/s, 37.7 mA at +0.005 km/s
  ESPRESSO      5234.63  75.5 -> 54.2 mA

The cause was the unbounded multi-Gaussian fit: weak neighbours (often noise
dips) slid onto the target line, flipped to emission or collapsed, and which
of those configurations ODR settled in changed with sub-pixel shifts. The
unweighted error fit, restarted from the guess, flickered the same way.

The data are the +-3.5 A windows around those lines from the HARPS s1d
(HARPS.2009-11-29T03:13:45.478_s1d_A) and ESPRESSO
(ADP.2023-11-03T14:25:11.752) spectra of HD 32564, already in the rest frame.

Tolerance. The EW of a fixed profile does not depend on where it sits. An
0.008 km/s shift moves the line by 1.6e-4 A, 0.016 HARPS pixels (0.03 ESPRESSO
pixels); the only legitimate change is how the same noise realisation is
resampled against the line, of order (shift / pixel) * sigma_EW, i.e. about
0.02-0.03 sigma_EW. We allow 0.1 sigma_EW (with a 0.05 mA floor): three to five
times that, yet a factor of 10-100 below the jumps above, which were 2-10
sigma_EW.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from species.ew import _extract_window, _measure_single_line, _merge_close_minima

C_KMS = 299792.458
DATA = Path(__file__).parent / "data" / "ew_shift_windows.npz"
SHIFTS_KMS = (0.0, 0.002, 0.005, 0.008)


def _windows():
    z = np.load(DATA)
    keys = sorted({k.rsplit("_", 1)[0] for k in z.files})
    return {k: (z[f"{k}_wave"], z[f"{k}_flux"], *z[f"{k}_meta"]) for k in keys}


WINDOWS = _windows()


def _measure(key, dv):
    wave, flux, line_wl, snr, resolution = WINDOWS[key]
    w, f, s = _extract_window(wave * (1.0 + dv / C_KMS), flux, snr,
                              float(line_wl), 3.0, False)
    return _measure_single_line(float(line_wl), w, f, s, float(resolution))


@pytest.mark.parametrize("key", sorted(WINDOWS))
def test_ew_is_continuous_under_sub_10ms_shifts(key):
    res = [_measure(key, dv) for dv in SHIFTS_KMS]
    valid = [r.is_valid for r in res]
    # HARPS 5587.58 used to flip valid/rejected between these shifts.
    assert all(valid), f"{key}: validity changed with shift: {valid}"
    ew = np.array([r.ew for r in res])
    sigma = min(max(r.ew_err_plus, r.ew_err_minus) for r in res)
    tol = max(0.1 * sigma, 0.05)
    assert np.ptp(ew) <= tol, (
        f"{key}: EW {np.round(ew, 3)} mA spread {np.ptp(ew):.3f} > {tol:.3f} mA"
    )


def test_errors_are_continuous_under_shift():
    """The err/EW > 0.5 MOOG cut needs stable errors, not only stable EWs."""
    for key in WINDOWS:
        err = np.array([max(r.ew_err_plus, r.ew_err_minus)
                        for r in (_measure(key, dv) for dv in SHIFTS_KMS)])
        assert np.ptp(err) <= 0.1 * err.min() + 0.05, (key, err)


def test_close_minima_merge_to_the_deepest_and_keep_the_target():
    wave = np.linspace(6000.0, 6002.0, 201)
    flux_norm = np.zeros_like(wave)
    for c, d in ((6000.50, -0.05), (6000.54, -0.08), (6001.00, -0.02),
                 (6001.03, -0.30), (6001.60, -0.10)):
        flux_norm += d * np.exp(-0.5 * ((wave - c) / 0.005) ** 2)
    detected = np.array([6000.50, 6000.54, 6001.00, 6001.03, 6001.60])
    out = _merge_close_minima(detected, 6001.00, wave, flux_norm, 0.09)
    # 6000.54 beats 6000.50; the target 6001.00 survives the deeper 6001.03.
    np.testing.assert_allclose(out, [6000.54, 6001.00, 6001.60])
    # No resolution known -> nothing merged.
    np.testing.assert_array_equal(
        _merge_close_minima(detected, 6001.00, wave, flux_norm, 0.0), detected)
