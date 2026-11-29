"""The fast MOOG build must give byte-identical output to the old -O0 build.

Builds the previous pinned moog17scat commit (53d3f64, no optimisation, formatted
Barklem read) and the current pinned commit (-O2 -ffp-contract=off, binary
Barklem read, no shell-outs) side by side, runs ``abfind`` on 90 interpolated
atmospheres (dwarfs, giants, F stars) and requires the ``summary.out`` files to
match byte for byte.

Needs gfortran, make, git and a moog17scat checkout. Set ``SPECIES_MOOG_SRC`` to
a local clone, otherwise github.com/jvines/moog17scat is cloned. The test skips
when any of these is unavailable.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from species.cli import _MOOG_BARKLEM_BIN
from species.moog.atmosphere_grid import AtmosphereGrid
from species.moog.wrapper import MOOGRunner

LINELIST = Path(__file__).resolve().parents[1] / "src/species/data/linelists/linelist.dat"

# (label, Teff range, logg, [Fe/H] range, vt range); 30 models each
CLASSES = (
    ("dwarf", (5500.0, 6100.0), 4.4, (-0.5, 0.3), (0.8, 1.5)),
    ("giant", (4200.0, 4800.0), 2.0, (-0.8, 0.1), (1.2, 2.2)),
    ("F", (6400.0, 6900.0), 4.2, (-0.3, 0.2), (1.4, 2.4)),
)
N_PER_CLASS = 30


def _write_linelist(path: Path, rng: np.random.Generator) -> int:
    rows = []
    for line in LINELIST.read_text().splitlines()[2:]:
        p = line.split()
        if len(p) < 5:
            continue
        wl, ep, gf, _name, ion = float(p[0]), float(p[1]), float(p[2]), p[3], float(p[4])
        rows.append(f"  {wl:7.2f}    {ion:4.1f}       {ep:5.2f}     {gf:6.3f}"
                    f"                       {rng.uniform(20.0, 110.0):7.4f}\n")
    path.write_text(" identity\n" + "".join(rows))
    return len(rows)


def test_new_build_installed_files(builds):
    _old, new = builds
    for name in _MOOG_BARKLEM_BIN:
        assert (new / name).exists()


def test_summary_byte_identical_on_90_models(builds, tmp_path, monkeypatch):
    # MOOG reads file names into 80-character buffers; a macOS $TMPDIR is longer.
    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    old, new = builds
    rng = np.random.default_rng(20261129)
    linelist = tmp_path / "lines.dat"
    assert _write_linelist(linelist, rng) > 100

    grid = AtmosphereGrid.get(new)
    runners = [MOOGRunner(moog_binary=str(d / "MOOGSILENT"), moog_data_dir=d)
               for d in (old, new)]

    n = 0
    with runners[0].open_session(linelist) as s_old, runners[1].open_session(linelist) as s_new:
        for label, (t0, t1), logg, (m0, m1), (v0, v1) in CLASSES:
            for _ in range(N_PER_CLASS):
                teff = rng.uniform(t0, t1)
                feh = rng.uniform(m0, m1)
                vt = rng.uniform(v0, v1)
                outs = []
                for s in (s_old, s_new):
                    assert grid.interpolate_and_write(teff, logg, feh, vt, s.model_path), label
                    s.run_abfind()
                    outs.append(s._summary.read_bytes())
                assert len(outs[0]) > 1000
                assert outs[0] == outs[1], f"{label} Teff={teff:.0f} [Fe/H]={feh:.2f}"
                n += 1
    assert n == 3 * N_PER_CLASS >= 50


SYNTH_LINES = """MOOG synth linelist
  6027.05    26.0         4.08     -1.090
  6151.62    26.0         2.18     -3.300
  6165.36    26.0         4.14     -1.460
  6705.10    26.0         4.61     -0.980
  6767.77    28.0         1.83     -2.170
"""


def test_synth_smoothed_byte_identical(builds, tmp_path, monkeypatch):
    """``synth`` goes through ``expint``, which caches its last result in locals.

    Without SAVE the -O2 build printed overflow stars for the empty wings of the
    spectrum and ``smooth`` died on them; the -O0 build did not.
    """
    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    old, new = builds
    linelist = tmp_path / "synth_lines.txt"
    linelist.write_text(SYNTH_LINES)
    grid = AtmosphereGrid.get(new)
    model = tmp_path / "m.atm"
    outs = []
    for d in (old, new):
        assert grid.interpolate_and_write(5777.0, 4.44, 0.0, 1.0, model)
        r = MOOGRunner(moog_binary=str(d / "MOOGSILENT"), moog_data_dir=d)
        smoothed = r.run_synth(model, linelist, wave_start=6024.05, wave_end=6030.05,
                               species_ids=[26.0], abundances=[0.0])
        outs.append(smoothed.read_bytes())
    assert len(outs[0]) > 1000
    assert outs[0] == outs[1]
