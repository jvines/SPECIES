"""A full ``Analyzer.run`` must not depend on which MOOG build it uses.

Runs the whole pipeline (rest frame, EWs, parameter solve, errors, abundances,
broadening) on the solar HARPS spectrum once with the old -O0 build and once
with the pinned fast build, and requires every number to be identical.

Needs the spectrum: set ``SPECIES_SUN_FITS`` to ``sun01_harps.fits``. Skips
otherwise (and when MOOG cannot be built, see conftest.py).
"""
from __future__ import annotations

import dataclasses
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

import species as sp
from species.analyzer import Analyzer
from species.config import Settings


def _run(build: Path, fits: Path, out: Path):
    cfg = Settings(atlas9_dir=Path("/nonexistent"), moog_binary=str(build / "MOOGSILENT"),
                   moog_data_dir=build, use_cache=False)
    spec = sp.Spectrum.from_fits(fits, star_name="sun")
    return Analyzer(spec, output_dir=out, config=cfg).run()


def _plain(v):
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: _plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _dump(res) -> dict:
    parts = {"params": res.params, "errors": res.errors, "broadening": res.broadening,
             "abundances": res.abundances, "ew": res.ew_results, "lines": res.lines}
    return {k: repr(_plain(v)) for k, v in parts.items()}


def test_solar_run_identical_between_builds(builds, monkeypatch):
    fits = os.environ.get("SPECIES_SUN_FITS")
    if not fits or not Path(fits).exists():
        pytest.skip("SPECIES_SUN_FITS not set")
    # The old build shells out to ``\\rm`` and ``clear`` through /bin/sh; dash
    # (Debian) cannot run ``\\rm``, which breaks its synth mode and makes it a
    # wrong reference. The fast build has no shell-outs. Use a bash /bin/sh.
    if subprocess.run(["sh", "-c", "\\rm -f /nonexistent_species_probe"],
                      capture_output=True).returncode != 0:
        pytest.skip("/bin/sh cannot run '\\rm' (dash): the -O0 reference build fails here")
    monkeypatch.setattr(tempfile, "tempdir", "/tmp")  # MOOG's 80-character file names
    old, new = builds
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        r_old = _run(old, Path(fits), Path(d) / "old")
        r_new = _run(new, Path(fits), Path(d) / "new")
    a, b = _dump(r_old), _dump(r_new)
    assert r_old.params.converged
    assert len(r_old.abundances) > 5
    for k in a:
        assert a[k] == b[k], f"{k} differs between the -O0 and the fast MOOG build"
