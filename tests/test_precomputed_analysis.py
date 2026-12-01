"""Precomputed preprocessing and opt-in cache work through Analyzer.run."""
from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

import species.analyzer as an
from species.analyzer import Analyzer
from species.atmosphere import AtmosphericParameters
from species.ccf import CCFResult, apply_doppler_correction
from species.cli import main
from species.config import Settings
from species.ew import EWResult
from tests.test_cache import _spec
from tests.test_parallel_ew import _byte_payload


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    ews = [EWResult(5000.0, 40.0, 40.0, 2.0, 2.0)]
    measure = Mock(return_value=ews)
    monkeypatch.setattr(an, "measure_equivalent_widths", measure)
    monkeypatch.setattr(an, "create_moog_linelist", lambda *a, **k: (1, 0))
    monkeypatch.setattr(an.AtmosphereFitter, "fit", lambda *a, **k: AtmosphericParameters(
        teff=5777.0, logg=4.44, feh=0.0, vt=1.0, converged=False))
    rest_calls = []

    def rest(spec, mask):
        rest_calls.append(1)
        ccf = CCFResult(rv=12.5, ccf_velocities=np.arange(3.0), ccf_values=np.ones(3),
                        gaussian_params=(1.0, 2.0, 3.0, 4.0))
        return replace(spec, wavelength=apply_doppler_correction(spec.wavelength, 12.5),
                       rv=12.5, ccf_result=ccf)

    monkeypatch.setattr(an.Spectrum, "to_rest_frame", rest)

    def analyzer(spec=None, **settings):
        cfg = Settings(output_dir=tmp_path / "out", compute_errors=False,
                       compute_abundances=False, compute_broadening=False, **settings)
        a = Analyzer(spec if spec is not None else _spec(), config=cfg)
        # Atmospheric solving is independent of preprocessing and requires MOOG.
        a._moog = object()
        a._grid = object()
        return a

    return analyzer, measure, rest_calls, ews


@pytest.mark.parametrize("rv", [0.0, 12.5])
def test_precomputed_ews_and_rv_skip_measurement(pipeline, rv):
    analyzer, measure, rest_calls, ews = pipeline
    a = analyzer()
    result = a.run(ew_results=ews, rv=rv)
    measure.assert_not_called()
    assert rest_calls == []
    assert result.ew_results is ews
    assert result.metadata.rv == rv
    assert a.spectrum.rv is None


def test_precomputed_rv_shifts_wavelengths_once(pipeline):
    analyzer, measure, rest_calls, _ = pipeline
    a = analyzer()
    original = a.spectrum.wavelength.copy()
    a.run(rv=12.5)
    np.testing.assert_array_equal(measure.call_args.args[0],
                                  apply_doppler_correction(original, 12.5))
    np.testing.assert_array_equal(a.spectrum.wavelength, original)
    assert rest_calls == []
    measure.reset_mock()
    corrected = replace(a.spectrum, wavelength=apply_doppler_correction(original, 12.5),
                        rv=12.5)
    analyzer(corrected).run(rv=12.5)
    np.testing.assert_array_equal(measure.call_args.args[0], corrected.wavelength)


def test_conflicting_precomputed_rv_is_rejected(pipeline):
    analyzer, _, _, _ = pipeline
    with pytest.raises(ValueError, match="rv"):
        analyzer(replace(_spec(), rv=12.5)).run(rv=20.0)


@pytest.mark.parametrize("rv", [np.nan, np.inf])
def test_nonfinite_precomputed_rv_is_rejected(pipeline, rv):
    analyzer, _, _, _ = pipeline
    with pytest.raises(ValueError, match="rv"):
        analyzer().run(rv=rv)


def test_supplied_empty_ews_do_not_trigger_measurement(pipeline):
    analyzer, measure, rest_calls, _ = pipeline
    result = analyzer().run(ew_results=[], rv=0.0)
    measure.assert_not_called()
    assert rest_calls == []
    assert result.ew_results == []


def test_full_analyzer_cache_hit_skips_both_stages(pipeline):
    analyzer, measure, rest_calls, _ = pipeline
    first = analyzer(use_cache=True, ew_workers=1).run()
    second = analyzer(use_cache=True, ew_workers=2).run()
    assert measure.call_count == 1
    assert len(rest_calls) == 1
    assert _byte_payload(first) == _byte_payload(second)


def test_cache_is_off_by_default(pipeline):
    analyzer, measure, rest_calls, _ = pipeline
    a = analyzer()
    assert a.config.use_cache is False
    a.run()
    analyzer().run()
    assert measure.call_count == 2
    assert len(rest_calls) == 2
    assert not a.cache_dir.exists()


@pytest.mark.parametrize("command", ["analyze", "ew-only"])
@pytest.mark.parametrize("flag, expected", [(None, None), ("--cache", True), ("--no-cache", False)])
def test_cli_cache_is_opt_in(monkeypatch, command, flag, expected):
    from species import cli
    seen = []
    monkeypatch.setattr(cli, "_cmd_" + command.replace("-", "_"),
                        lambda args: seen.append(args.use_cache) or 0)
    argv = [command, "star.fits"] + ([flag] if flag else [])
    assert main(argv) == 0
    assert seen == [expected]


def test_precomputed_rv_estimates_missing_snr(pipeline, monkeypatch):
    analyzer, measure, rest_calls, _ = pipeline
    snr = Mock(return_value=77.0)
    monkeypatch.setattr(an, "compute_snr", snr, raising=False)
    spec = replace(_spec(), snr=0.0)
    result = analyzer(spec).run(rv=12.5)
    assert result.metadata.snr == 77.0
    snr.assert_called_once()
    np.testing.assert_array_equal(snr.call_args.args[0],
                                  apply_doppler_correction(spec.wavelength, 12.5))
    np.testing.assert_array_equal(snr.call_args.args[1], spec.flux)
    assert measure.call_args.args[2] == 77.0
    assert rest_calls == []
    assert spec.snr == 0.0


def test_precomputed_ews_still_obtain_missing_rv(pipeline):
    analyzer, measure, rest_calls, ews = pipeline
    result = analyzer().run(ew_results=ews)
    assert result.ew_results is ews
    assert result.metadata.rv == 12.5
    measure.assert_not_called()
    assert rest_calls == [1]
