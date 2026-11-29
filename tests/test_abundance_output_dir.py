"""The abundance line list goes to the star's own output directory.

It was written to ``config.output_dir``, which every star of a batch shares:
each star overwrote the previous star's list, and in a parallel batch one star
could be handed another star's EWs between writing the file and MOOG reading it.
"""
from types import SimpleNamespace

import numpy as np

import species.abundances as ab
from species.config import Settings
from species.ew import EWResult, LineList
from species.moog.wrapper import MOOGError


class _NoMoog:
    def open_session(self, path):
        raise MOOGError("stop after the line list is written")


def _fake_ews(config):
    ll = LineList.from_file(config.linelist_ab_path)
    return [EWResult(wavelength=float(w), ew=40.0, ew_median=40.0,
                     ew_err_plus=2.0, ew_err_minus=2.0) for w in ll.wavelengths]


def test_linelist_written_to_the_given_output_dir(monkeypatch, tmp_path):
    shared = tmp_path / "shared"
    star = tmp_path / "star_a"
    cfg = Settings(output_dir=shared)
    monkeypatch.setattr(ab, "measure_equivalent_widths",
                        lambda *a, **k: _fake_ews(cfg))
    params = SimpleNamespace(converged=True, teff=5777.0, logg=4.44, feh=0.0, vt=1.0)
    out = ab.determine_abundances(params, np.ones(3), np.ones(3), 100.0, cfg,
                                  _NoMoog(), None, output_dir=star)
    assert out == {}
    assert (star / "moog_ab_linelist.txt").exists()
    assert not (shared / "moog_ab_linelist.txt").exists()

