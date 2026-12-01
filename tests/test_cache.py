"""The rest-frame / equivalent-width cache restored from the original SPECIES."""
from __future__ import annotations

import numpy as np
import pytest

import species.analyzer as an
from species.analyzer import Analyzer
from species.cache import cached_ew_measurement, cached_rest_frame
from species.ccf import CCFResult, apply_doppler_correction
from species.config import Settings
from species.ew import EWResult
from species.spectrum import Spectrum


def _spec(flux_scale: float = 1.0) -> Spectrum:
    wl = np.linspace(5000.0, 5100.0, 500)
    flux = flux_scale * (1.0 + 0.1 * np.sin(wl))
    return Spectrum(wavelength=wl, flux=flux, snr=80.0, instrument="HARPS", star_name="s1")


@pytest.fixture
def counting_rest_frame(monkeypatch):
    calls = []

    def fake(self, mask_path):
        calls.append(1)
        ccf = CCFResult(rv=12.5, ccf_velocities=np.arange(3.0), ccf_values=np.ones(3),
                        gaussian_params=(1.0, 2.0, 3.0, 4.0))
        return Spectrum(
            wavelength=apply_doppler_correction(self.wavelength, 12.5), flux=self.flux,
            snr=77.0, instrument=self.instrument, star_name=self.star_name, rv=12.5,
            header=self.header, ccf_result=ccf, resolution=self.resolution,
        )

    monkeypatch.setattr(Spectrum, "to_rest_frame", fake)
    return calls


@pytest.fixture
def mask(tmp_path):
    p = tmp_path / "mask.mas"
    p.write_text("5000 5001 1\n")
    return p


def test_rest_frame_reused_when_unchanged(tmp_path, mask, counting_rest_frame):
    first = cached_rest_frame(_spec(), mask, tmp_path / "c")
    second = cached_rest_frame(_spec(), mask, tmp_path / "c")
    assert len(counting_rest_frame) == 1
    assert second.rv == first.rv == 12.5
    assert second.snr == first.snr == 77.0
    np.testing.assert_array_equal(second.wavelength, first.wavelength)
    np.testing.assert_array_equal(second.flux, first.flux)
    assert second.ccf_result.gaussian_params == first.ccf_result.gaussian_params
    assert second.star_name == "s1" and second.instrument == "HARPS"


def test_rest_frame_invalidated_by_spectrum_and_mask(tmp_path, mask, counting_rest_frame):
    cached_rest_frame(_spec(), mask, tmp_path / "c")
    cached_rest_frame(_spec(flux_scale=1.0001), mask, tmp_path / "c")
    assert len(counting_rest_frame) == 2
    mask.write_text("5000 5001 2\n")
    cached_rest_frame(_spec(flux_scale=1.0001), mask, tmp_path / "c")
    assert len(counting_rest_frame) == 3
    cached_rest_frame(_spec(flux_scale=1.0001), mask, tmp_path / "c")
    assert len(counting_rest_frame) == 3


def test_rest_frame_recompute_and_disabled(tmp_path, mask, counting_rest_frame):
    cached_rest_frame(_spec(), mask, tmp_path / "c")
    cached_rest_frame(_spec(), mask, tmp_path / "c", recompute=True)
    assert len(counting_rest_frame) == 2
    cached_rest_frame(_spec(), mask, tmp_path / "c")        # entry rewritten, valid
    assert len(counting_rest_frame) == 2
    cached_rest_frame(_spec(), mask, tmp_path / "d", enabled=False)
    cached_rest_frame(_spec(), mask, tmp_path / "d", enabled=False)
    assert len(counting_rest_frame) == 4
    assert not (tmp_path / "d").exists()


class _Counter:
    def __init__(self):
        self.n = 0

    def __call__(self, wl, flux, snr, linelist, **kw):
        self.n += 1
        return [EWResult(wavelength=5000.0 + self.n * 0 + float(kw.get("vsini", 0.0)),
                         ew=10.0, ew_median=10.0, ew_err_plus=1.0, ew_err_minus=1.0)]


@pytest.fixture
def lines(tmp_path):
    p = tmp_path / "lines.dat"
    p.write_text(" WL Excit loggf Elm_Ion lt\n------\n5000.0 1.0 -1.0 FeI 26.0\n")
    return p


def _ew(measure, lines, cdir, spec=None, **kw):
    spec = spec or _spec()
    return cached_ew_measurement(measure, spec.wavelength, spec.flux, spec.snr, lines,
                                 cdir, "ew_fe", **kw)


def test_ew_reused_when_unchanged(tmp_path, lines):
    m = _Counter()
    a = _ew(m, lines, tmp_path / "c", resolution=115000.0, vsini=1.0)
    b = _ew(m, lines, tmp_path / "c", resolution=115000.0, vsini=1.0)
    assert m.n == 1
    assert a == b


@pytest.mark.parametrize("change", ["line_list", "resolution", "vsini", "flux", "snr"])
def test_ew_invalidated_by_any_input(tmp_path, lines, change):
    m = _Counter()
    kw = dict(resolution=115000.0, vsini=1.0)
    spec = _spec()
    _ew(m, lines, tmp_path / "c", spec, **kw)
    if change == "line_list":
        lines.write_text(lines.read_text() + "5001.0 1.0 -1.0 FeI 26.0\n")
    elif change == "resolution":
        kw["resolution"] = 48000.0
    elif change == "vsini":
        kw["vsini"] = 2.0
    elif change == "flux":
        spec = _spec(flux_scale=1.001)
    elif change == "snr":
        spec = Spectrum(wavelength=spec.wavelength, flux=spec.flux, snr=81.0)
    _ew(m, lines, tmp_path / "c", spec, **kw)
    assert m.n == 2


def test_ew_invalidated_by_measurement_code(tmp_path, lines, monkeypatch):
    import species.cache as cache
    m = _Counter()
    _ew(m, lines, tmp_path / "c")
    monkeypatch.setattr(cache, "_module_digest", lambda mod: "changed")
    _ew(m, lines, tmp_path / "c")
    assert m.n == 2


def test_ew_recompute_disabled_and_corrupt(tmp_path, lines):
    m = _Counter()
    c = tmp_path / "c"
    _ew(m, lines, c)
    _ew(m, lines, c, recompute=True)
    assert m.n == 2
    _ew(m, lines, c)
    assert m.n == 2
    (c / "ew_fe.pkl").write_bytes(b"not a pickle")
    _ew(m, lines, c)
    assert m.n == 3
    _ew(m, lines, tmp_path / "off", enabled=False)
    assert m.n == 4 and not (tmp_path / "off").exists()


def test_analyzer_reruns_hit_cache_and_flag_forces(tmp_path, monkeypatch, counting_rest_frame):
    m = _Counter()
    monkeypatch.setattr(an, "measure_equivalent_widths", m)
    cfg = Settings(output_dir=tmp_path / "out", use_cache=True)
    a = Analyzer(_spec(), output_dir=tmp_path / "out", config=cfg)
    a.run_ew_only()
    assert (len(counting_rest_frame), m.n) == (1, 1)
    Analyzer(_spec(), output_dir=tmp_path / "out", config=Settings(use_cache=True)).run_ew_only()
    assert (len(counting_rest_frame), m.n) == (1, 1)             # fully reused
    forced = Settings(recompute=True, use_cache=True)
    Analyzer(_spec(), output_dir=tmp_path / "out", config=forced).run_ew_only()
    assert (len(counting_rest_frame), m.n) == (2, 2)
    nocache = Settings(use_cache=False)
    Analyzer(_spec(), output_dir=tmp_path / "other", config=nocache).run_ew_only()
    assert (len(counting_rest_frame), m.n) == (3, 3)
    assert not (tmp_path / "other" / "cache").exists()


def test_shared_cache_dir_is_per_star(tmp_path):
    cfg = Settings(cache_dir=tmp_path / "shared")
    s1 = Analyzer(_spec(), output_dir=tmp_path / "o1", config=cfg)
    s2 = Analyzer(Spectrum(wavelength=_spec().wavelength, flux=_spec().flux, snr=80.0,
                           star_name="s2"), output_dir=tmp_path / "o2", config=cfg)
    assert s1.cache_dir == tmp_path / "shared" / "s1"
    assert s2.cache_dir == tmp_path / "shared" / "s2"


def test_real_ew_roundtrip_equals_fresh(tmp_path):
    """Cached EWResults (with their line data) equal a fresh measurement."""
    from species.ew import measure_equivalent_widths

    wl = np.linspace(5480.0, 5510.0, 3000)
    flux = 1.0 - 0.4 * np.exp(-0.5 * ((wl - 5494.47) / 0.06) ** 2)
    lines = tmp_path / "one.dat"
    lines.write_text(" WL Excit loggf Elm_Ion lt\n------\n5494.47 4.07 -1.96 FeI 26.0\n")
    fresh = cached_ew_measurement(measure_equivalent_widths, wl, flux, 200.0, lines,
                                  tmp_path / "c", "ew_fe", resolution=115000.0)
    again = cached_ew_measurement(lambda *a, **k: pytest.fail("recomputed"), wl, flux,
                                  200.0, lines, tmp_path / "c", "ew_fe", resolution=115000.0)
    assert fresh[0].is_valid
    assert again[0].ew == fresh[0].ew
    assert again[0].ew_median == fresh[0].ew_median
    np.testing.assert_array_equal(again[0].line_data.ew_dist, fresh[0].line_data.ew_dist)
