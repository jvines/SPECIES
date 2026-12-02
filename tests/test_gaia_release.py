"""Gaia release selection for the photometric initial guess."""

from __future__ import annotations

import logging
import time
from unittest import mock

import numpy as np
import pytest

from species import photometry as ph


def test_dr4_adql_shape():
    adql = ph._dr4_cone_adql(310.0, -20.5)
    assert "gaiadr4.gaia_source" in adql
    assert "teff" in adql and "logg" in adql
    assert "gaiadr3" not in adql
    assert "TOP 1" in adql and "ORDER BY dist ASC" in adql
    # 5 arcsec in degrees
    assert f"{5 / 3600:.10f}" in adql
    assert "310.00000000" in adql and "-20.50000000" in adql


def test_dr4_query_uses_tap_and_reads_teff(caplog):
    from astropy.table import Table

    tab = Table({"source_id": [1], "teff": [5014.0], "logg": [3.49], "dist": [0.0]})
    with mock.patch.object(ph, "_run_dr4_adql", return_value=tab) as run:
        out = ph._query_gaia_dr4(310.0, -20.5)
    assert "gaiadr4.gaia_source" in run.call_args[0][0]
    assert out == {"gaia_teff": 5014.0, "gaia_logg": 3.49}
    with caplog.at_level(logging.INFO, logger=ph.__name__):
        assert ph._estimate_teff(out, False, "DR4") == 5014.0
    assert "Using Gaia DR4 Teff" in caplog.text


def test_dr4_failure_is_nonfatal():
    with mock.patch.object(ph, "_run_dr4_adql", side_effect=RuntimeError("429")):
        assert ph._query_gaia_dr4(1.0, 2.0) == {}


def test_dr4_masked_values_dropped():
    from astropy.table import Table

    tab = Table({"teff": np.ma.masked_array([5000.0], mask=[True]),
                 "logg": [4.4]})
    with mock.patch.object(ph, "_run_dr4_adql", return_value=tab):
        assert ph._query_gaia_dr4(1.0, 2.0) == {"gaia_logg": 4.4}


def _vizier_stub(catalogs):
    from astropy.table import Table

    class V:
        def __init__(self, **kw):
            pass

        def query_region(self, coord, radius=None, catalog=None):
            catalogs.append(catalog)
            if catalog == "I/355/gaiadr3":
                return [Table({"Teff": [5800.0], "logg": [4.4]})]
            return []

    return V


def test_dr3_still_uses_vizier_and_dr4_not_called():
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    seen: list = []
    with mock.patch.object(ph, "_run_dr4_adql") as run:
        out = ph._query_vizier(None, 10.0, 20.0, _vizier_stub(seen), SkyCoord, u,
                               gaia_release="DR3")
    run.assert_not_called()
    assert "I/355/gaiadr3" in seen
    assert out["gaia_teff"] == 5800.0


def test_dr4_default_skips_vizier_gaia():
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    seen: list = []
    with mock.patch.object(ph, "_query_gaia_dr4", return_value={"gaia_teff": 5100.0}):
        out = ph._query_vizier(None, 10.0, 20.0, _vizier_stub(seen), SkyCoord, u)
    assert "I/355/gaiadr3" not in seen
    assert out["gaia_teff"] == 5100.0


def test_estimate_initial_params_threads_release():
    pytest.importorskip("astroquery")  # optional extra: species[photometry]
    with mock.patch.object(ph, "_query_vizier", return_value={"gaia_teff": 5014.0}) as q:
        est = ph.estimate_initial_params(ra=1.0, dec=2.0)
        assert q.call_args.kwargs["gaia_release"] == "DR4"
        ph.estimate_initial_params(ra=1.0, dec=2.0, gaia_release="dr3")
        assert q.call_args.kwargs["gaia_release"] == "DR3"
    assert est.teff == 5014.0 and est.source == "photometric"


def test_bad_release_raises():
    with pytest.raises(ValueError):
        ph.estimate_initial_params(ra=1.0, dec=2.0, gaia_release="DR5")


@pytest.mark.network
def test_live_dr4_smoke_source_id():
    """Live ESA TAP query; skipped when the archive is unreachable/overloaded."""
    Gaia = pytest.importorskip("astroquery.gaia").Gaia

    adql = ("SELECT source_id, teff, logg FROM gaiadr4.gaia_source "
            "WHERE source_id = 6837758363830179328")
    last = None
    for attempt in range(3):
        try:
            tab = Gaia.launch_job(adql).get_results()
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(5 * 2**attempt)
    else:
        pytest.skip(f"Gaia archive unreachable/overloaded: {last}")
    assert len(tab) == 1
    assert 4900 < float(tab["teff"][0]) < 5100
    assert 3.3 < float(tab["logg"][0]) < 3.7
