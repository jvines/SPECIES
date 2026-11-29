"""The Broyden and simplex solvers honour `boundaries`, and the simplex
honours `hold` (both were accepted and ignored). MOOG is replaced by a smooth
analytic stand-in, so these run without a MOOG install."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from species.atmosphere import AtmosphereFitter

TRUTH = dict(teff=5600.0, logg=4.30, feh=-0.20, vt=1.10)


def _fake_result(teff, logg, feh, vt, fe_solar=7.50):
    """Diagnostics that vanish at TRUTH and are linear around it."""
    ab = TRUTH["feh"] + 0.5 * (feh - TRUTH["feh"]) + 0.0001 * (teff - TRUTH["teff"])
    return SimpleNamespace(
        ep_slope=-2e-5 * (teff - TRUTH["teff"]),
        fe_i_fe_ii_diff=0.3 * (logg - TRUTH["logg"]) - 1e-5 * (teff - TRUTH["teff"]),
        rw_slope=-0.1 * (vt - TRUTH["vt"]),
        fe_i_abundance=fe_solar + ab,
        fe_ii_abundance=fe_solar + ab,
        n_fe_i=100, n_fe_ii=15,
    )


def _simplex_fitter(calls):
    f = AtmosphereFitter.__new__(AtmosphereFitter)
    f.config = SimpleNamespace(fe_solar=7.50, tolerance=SimpleNamespace(ab=1e-3))

    def run(teff, logg, feh, vt, linelist_path):
        calls.append((teff, logg, feh, vt))
        return _fake_result(teff, logg, feh, vt)
    f._run_moog = run
    return f


def test_broyden_bounds_override_by_name():
    b = AtmosphereFitter._broyden_bounds({"temperature": (5000.0, 6000.0)})
    assert tuple(b[0]) == (5000.0, 6000.0)
    assert np.array_equal(b[1:], AtmosphereFitter._BOUNDS[1:])
    assert np.array_equal(AtmosphereFitter._broyden_bounds(None), AtmosphereFitter._BOUNDS)
    with pytest.raises(ValueError):
        AtmosphereFitter._broyden_bounds({"teff": (5000.0, 6000.0)})
    with pytest.raises(ValueError):
        AtmosphereFitter._broyden_bounds({"gravity": (4.0, 3.0)})


def test_simplex_holds_gravity():
    calls = []
    f = _simplex_fitter(calls)
    out = f._fit_simplex("x", (0.0, 5500.0, 4.00, 1.0), ["gravity"], None)
    assert out.logg == 4.00
    assert all(c[1] == 4.00 for c in calls)
    assert abs(out.teff - TRUTH["teff"]) < 200      # the free ones still move


def test_simplex_holds_metallicity_without_iterating():
    calls = []
    f = _simplex_fitter(calls)
    out = f._fit_simplex("x", (0.1, 5500.0, 4.2, 1.0), ["metallicity"], None)
    assert out.feh == 0.1
    assert all(c[2] == 0.1 for c in calls)


def test_simplex_stays_inside_boundaries():
    calls = []
    f = _simplex_fitter(calls)
    out = f._fit_simplex("x", (0.0, 5800.0, 4.4, 1.0), [],
                         {"temperature": (5700.0, 6000.0)})
    assert all(5700.0 <= c[0] <= 6000.0 for c in calls)
    assert 5700.0 <= out.teff <= 6000.0
