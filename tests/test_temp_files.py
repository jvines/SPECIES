"""Analyses must not leave temporary model / line-list files behind.

Analyzer._make_model writes the final atmosphere to a temp file that was never
removed, one per analysis, and BroadeningFitter left its synthesis line list.
"""
from pathlib import Path

import numpy as np

import species.analyzer as an
from species.atmosphere import AtmosphericParameters
from species.config import Settings
from species.ew import EWResult
from species.moog.parser import AbfindResult
from species.spectrum import Spectrum


class _FakeMoog:
    def __init__(self):
        self.models = []

    def run_abfind(self, model_path, linelist_path, read_mode="linearregression"):
        assert Path(model_path).exists()
        self.models.append(Path(model_path))
        return AbfindResult()


def test_final_model_removed(monkeypatch, tmp_path):
    cfg = Settings(output_dir=tmp_path, compute_errors=False, compute_abundances=False,
                   compute_broadening=False, compute_rest_frame=False)
    monkeypatch.setattr(an, "measure_equivalent_widths",
                        lambda *a, **k: [EWResult(5000.0, 40.0, 40.0, 2.0, 2.0)])
    monkeypatch.setattr(an, "create_moog_linelist", lambda *a, **k: (1, 0))
    monkeypatch.setattr(an.AtmosphereFitter, "fit", lambda self, *a, **k: AtmosphericParameters(
        teff=5777.0, logg=4.44, feh=0.0, vt=1.0, converged=True))
    spec = Spectrum.from_arrays(np.linspace(5000, 6000, 100), np.ones(100), 100.0,
                                instrument="HARPS", star_name="t")
    a = an.Analyzer(spec, output_dir=tmp_path, config=cfg)
    fake = _FakeMoog()
    a._moog = fake
    a.run()
    assert len(fake.models) == 1
    assert not fake.models[0].exists()


class _FakeGrid:
    def interpolate_and_write(self, teff, logg, feh, vt, path, fe_solar=7.5):
        Path(path).write_text("model")
        return True


class _SynthFails:
    def run_synth(self, *a, **k):
        raise RuntimeError("no MOOG in this test")


def test_broadening_fit_removes_its_temp_files(tmp_path):
    import tempfile

    from species.broadening import BroadeningFitter
    before = set(Path(tempfile.gettempdir()).glob("species_*"))
    bf = BroadeningFitter(Settings(output_dir=tmp_path), _SynthFails(), _FakeGrid())
    wave = np.arange(5990.0, 6800.0, 0.02)
    flux = 1.0 - 0.1 * np.exp(-0.5 * ((wave[:, None] - np.array(
        [6027.05, 6151.62, 6165.36, 6705.10])) / 0.05) ** 2).sum(axis=1)
    bf.fit(wave, flux, 100.0, AtmosphericParameters(teff=5777.0, logg=4.44, feh=0.0,
                                                   vt=1.0, converged=True))
    after = set(Path(tempfile.gettempdir()).glob("species_*"))
    assert after - before == set()
