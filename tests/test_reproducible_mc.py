"""Monte Carlo error estimates must not depend on the global numpy random state.

The EW error came from 1000 draws of the unseeded global generator, and that
error decides the ``ew_err / ew > 0.5`` cut in ``select_moog_lines``. Two runs
on the same solar HARPS spectrum fitted 129 and 130 Fe lines (Fe I 5811.91 in
one, out of the other), so the parameters were not reproducible.
"""
from __future__ import annotations

import numpy as np

from species.broadening import _monte_carlo_error
from species.ew import SingleGaussian, _measure_single_line


def _line_spectrum(seed=1, snr=60.0):
    rng = np.random.default_rng(seed)
    wave = np.arange(6000.0, 6006.0, 0.02)
    flux = 1.0 - 0.12 * np.exp(-0.5 * ((wave - 6003.0) / 0.06) ** 2)
    return wave, flux + rng.normal(0, 1 / snr, wave.size)


def test_ew_error_identical_across_runs_and_global_state():
    wave, flux = _line_spectrum()
    np.random.seed(1)
    a = _measure_single_line(6003.0, wave, flux, 60.0)
    np.random.seed(999)
    np.random.normal(size=12345)  # move the global state well away
    b = _measure_single_line(6003.0, wave, flux, 60.0)
    assert a.ew > 0
    assert (a.ew, a.ew_median, a.ew_err_plus, a.ew_err_minus) == \
        (b.ew, b.ew_median, b.ew_err_plus, b.ew_err_minus)


def test_ew_distribution_default_is_seeded():
    g = SingleGaussian(a=-0.1, m=6003.0, s=0.06, err_a=0.01, err_m=0.003, err_s=0.004)
    x = np.arange(6002.0, 6004.0, 0.02)
    np.random.seed(3)
    d1 = g.ew_distribution(x, 0.02)
    np.random.seed(4)
    d2 = g.ew_distribution(x, 0.02)
    np.testing.assert_array_equal(d1, d2)
    # An explicit generator is still honoured.
    d3 = g.ew_distribution(x, 0.02, rng=np.random.default_rng(12))
    assert not np.array_equal(d1, d3)


def test_vsini_mc_error_repeatable():
    wave, flux = _line_spectrum()
    v = np.linspace(0.5, 10, 40)
    chi2 = (v - 4.0) ** 2 + 1.0
    np.random.seed(5)
    e1 = _monte_carlo_error(wave, flux - 1.0, 60.0, 150, 10, v, chi2)
    np.random.seed(6)
    e2 = _monte_carlo_error(wave, flux - 1.0, 60.0, 150, 10, v, chi2)
    assert e1 == e2
