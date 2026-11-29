"""The fast MOOG build must give byte-identical output to the old -O0 build.

Builds the previous pinned moog17scat commit (53d3f64, no optimisation, formatted
Barklem read) and the current pinned commit (-O2 -ffp-contract=off, binary
Barklem read, no shell-outs) side by side, runs ``abfind`` on 54 interpolated
atmospheres (dwarfs, giants, F stars) and requires the ``summary.out`` files to
match byte for byte.

Needs gfortran, make, git and a moog17scat checkout. Set ``SPECIES_MOOG_SRC`` to
a local clone, otherwise github.com/jvines/moog17scat is cloned. The test skips
when any of these is unavailable.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from species.cli import MOOG_PINNED_COMMIT, _MOOG_BARKLEM_BIN, _patch_moog_path
from species.moog.atmosphere_grid import AtmosphereGrid
from species.moog.wrapper import MOOGRunner

OLD_COMMIT = "53d3f645f18c1acfb568c5ed7ea0c4e4551ef5e5"
REPO_URL = "https://github.com/jvines/moog17scat.git"
LINELIST = Path(__file__).resolve().parents[1] / "src/species/data/linelists/linelist.dat"

# (label, Teff range, logg, [Fe/H] range, vt range); 18 models each
CLASSES = (
    ("dwarf", (5500.0, 6100.0), 4.4, (-0.5, 0.3), (0.8, 1.5)),
    ("giant", (4200.0, 4800.0), 2.0, (-0.8, 0.1), (1.2, 2.2)),
    ("F", (6400.0, 6900.0), 4.2, (-0.3, 0.2), (1.4, 2.4)),
)
N_PER_CLASS = 18


def _build(src: str, commit: str, dest: Path) -> Path:
    subprocess.run(["git", "clone", "-q", src, str(dest)], check=True,
                   capture_output=True, timeout=300)
    subprocess.run(["git", "checkout", "-q", commit], cwd=dest, check=True,
                   capture_output=True)
    if commit == OLD_COMMIT:
        # The old commit predates the "$ edit descriptor needs a comma" fix, so
        # on gfortran >= 14 it dies in its first screen message. Apply that
        # text-formatting-only fix so the reference binary runs at all.
        for f in ("Getasci.f", "Makeplot.f", "Putasci.f", "Writenumber.f"):
            p = dest / f
            p.write_text(p.read_text().replace("$)'", ",$)'"))
    _patch_moog_path(dest)
    subprocess.run(["make"], cwd=dest, check=True, capture_output=True, timeout=900)
    assert (dest / "MOOGSILENT").exists()
    return dest


@pytest.fixture(scope="module")
def builds():
    for tool in ("gfortran", "make", "git"):
        if shutil.which(tool) is None:
            pytest.skip(f"{tool} not available")
    src = os.environ.get("SPECIES_MOOG_SRC", REPO_URL)
    root = Path(tempfile.mkdtemp(prefix="mb_", dir="/tmp"))
    try:
        try:
            old = _build(src, OLD_COMMIT, root / "old")
            new = _build(src, MOOG_PINNED_COMMIT, root / "new")
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
            pytest.skip(f"cannot build MOOG from {src}: {e}")
        yield old, new
    finally:
        shutil.rmtree(root, ignore_errors=True)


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


def test_summary_byte_identical_on_54_models(builds, tmp_path, monkeypatch):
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
