"""Shared fixtures: the old (-O0) and the pinned fast MOOG builds, built once."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from species.cli import MOOG_PINNED_COMMIT, _patch_moog_path

OLD_COMMIT = "53d3f645f18c1acfb568c5ed7ea0c4e4551ef5e5"
REPO_URL = "https://github.com/jvines/moog17scat.git"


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


@pytest.fixture(scope="session")
def builds():
    """(old, new) moog17scat build directories; skips when they cannot be built."""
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
