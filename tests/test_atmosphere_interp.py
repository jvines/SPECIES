"""The shared-triangulation interpolation must reproduce the per-column one.

interpolate_and_write used to build one LinearNDInterpolator (one qhull
Delaunay) per model column, seven per grid neighbourhood. It now builds one over
the stacked columns. Same vertices, same triangulation, same barycentric
weights: the written models must be byte-identical to the old ones.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import LinearNDInterpolator

from species.moog.atmosphere_grid import AtmosphereGrid, _MOOG_MOLECULES


def _reference_model(grid, teff, logg, feh, micro, fe_solar=7.50):
    """The pre-change algorithm: one interpolator per column, no cache."""
    g = grid.grid
    mask = ((np.abs(g["tgrid"] - teff) <= 301.0) & (np.abs(g["mgrid"] - feh) <= 0.501)
            & (np.abs(g["ggrid"] - logg) <= 0.501))
    pts = np.column_stack([g["tgrid"][mask], g["ggrid"][mask], g["mgrid"][mask]])
    cols = []
    for k in range(7):
        col = LinearNDInterpolator(pts, g[f"col{k}"][mask], rescale=True)(
            np.array([[teff, logg, feh]])).ravel()
        if not np.all(np.isfinite(col)):
            return None
        cols.append(col)
    out = ["KURUCZ\n", f"          Teff = {teff:5.0f} log g = {logg:4.2f}\n",
           f"NTAU        {len(cols[0]):3.0f}\n"]
    for i in range(len(cols[0])):
        out.append(f" {cols[0][i]:14.8E}  {cols[1][i]:7.1f}"
                   f" {cols[2][i]:9.3E} {cols[3][i]:9.3E}"
                   f" {cols[4][i]:9.3E} {cols[5][i]:9.3E}"
                   f" {cols[6][i]:9.3E}\n")
    out += [f"    {micro:5.3f}e+05\n", f"NATOMS     1  {feh:5.2f}\n",
            f"      26.0   {feh + fe_solar:4.2f}\n", "NMOL      19\n", _MOOG_MOLECULES]
    return "".join(out)


@pytest.fixture(scope="module")
def grid():
    g = AtmosphereGrid(Path("/nonexistent"))  # falls back to the bundled grid
    try:
        g.grid
    except Exception as exc:  # pragma: no cover - grid missing in this install
        pytest.skip(f"ATLAS9 grid not available: {exc}")
    return g


def test_models_byte_identical_to_per_column_interpolation(grid, tmp_path):
    rng = np.random.default_rng(42)
    centres = [(5777, 4.44, 0.0), (4400, 2.0, -0.7), (6600, 4.1, -0.3), (5100, 3.3, -1.6)]
    checked = 0
    for t0, g0, m0 in centres:
        for _ in range(25):
            teff = t0 + 150 * rng.standard_normal()
            logg = g0 + 0.3 * rng.standard_normal()
            feh = m0 + 0.15 * rng.standard_normal()
            micro = 1.0 + 0.3 * rng.random()
            out = tmp_path / "m.atm"
            ok = grid.interpolate_and_write(teff, logg, feh, micro, out)
            ref = _reference_model(grid, teff, logg, feh, micro)
            # The reference has no in-grid checks beyond finiteness, so only
            # compare where the production code produced a model.
            if ok:
                assert ref is not None
                assert out.read_text() == ref
                checked += 1
    assert checked > 60


def test_cache_is_bounded_and_keyed_by_nodes(grid, tmp_path):
    grid.__dict__.pop("_interp_cache", None)
    out = tmp_path / "m.atm"
    for teff in np.arange(4000, 7000, 50.0):
        grid.interpolate_and_write(teff, 4.0, 0.0, 1.0, out)
    cache = grid.__dict__["_interp_cache"]
    assert 0 < len(cache) <= AtmosphereGrid._interp_cache_maxsize
    # A repeated point is served from the cache, not rebuilt.
    n = len(cache)
    first = next(reversed(cache))
    grid.interpolate_and_write(6950.0, 4.0, 0.0, 1.0, out)
    assert len(cache) == n and next(reversed(cache)) == first
