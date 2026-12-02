"""On-disk cache of the per-star work that does not depend on the solver.

The CCF rest-frame correction and the equivalent-width measurements are most of
the run time (87 % for the Sun) and depend only on the spectrum, the line list
and the measurement settings. The original SPECIES kept them in ``Spectra/`` and
``EW/`` and skipped them on a rerun unless ``-refit`` / ``-recompute`` was given;
this restores that.

Every entry stores the hash of everything it depends on. A load whose key does
not match the current inputs is a miss, so a changed spectrum, line list,
resolution, vsini/vmac, mask or measurement code recomputes by itself. The
``Settings.recompute`` flag (``--recompute`` on the command line) forces a
recomputation and overwrites the entries; ``Settings.use_cache = False`` neither
reads nor writes them.
"""

from __future__ import annotations

import hashlib
import logging
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

#: Bump when the layout of a cache entry changes.
CACHE_FORMAT = 1


def _update_array(h: "hashlib._Hash", a) -> None:
    arr = np.ascontiguousarray(np.asarray(a))
    h.update(str((arr.dtype.str, arr.shape)).encode())
    h.update(arr.tobytes())


def file_digest(path: Path | str | None) -> str:
    """SHA-256 of a file's bytes ('' for ``None``)."""
    if path is None:
        return ""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _module_digest(module) -> str:
    """Hash of a module's source, so a change to the measurement code invalidates."""
    return file_digest(module.__file__)


def make_key(*parts) -> str:
    """Hash arrays, strings, numbers and ``None`` into one hex digest."""
    h = hashlib.sha256()
    h.update(f"species-cache-{CACHE_FORMAT}".encode())
    for p in parts:
        if isinstance(p, np.ndarray) or (
            hasattr(p, "__len__") and not isinstance(p, (str, bytes))
        ):
            _update_array(h, p)
        else:
            h.update(repr(p).encode())
        h.update(b"|")
    return h.hexdigest()


def _load(path: Path, key: str):
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            entry = pickle.load(f)
    except Exception as exc:  # corrupt or from another version: a miss
        logger.warning("Ignoring unreadable cache file %s (%s)", path, exc)
        return None
    if not isinstance(entry, dict) or entry.get("key") != key:
        return None
    return entry["value"]


def _store(path: Path, key: str, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump({"key": key, "value": value}, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def cached_rest_frame(spec, mask_path, cache_dir: Path | None, *, enabled: bool = True,
                      recompute: bool = False):
    """``spec.to_rest_frame(mask_path)`` with an on-disk cache.

    Only the radial velocity, the CCF and the S/N are stored; the Doppler-shifted
    wavelength array is rebuilt from the input spectrum.
    """
    if not enabled or cache_dir is None:
        return spec.to_rest_frame(mask_path)

    from species import ccf as ccf_module
    from species import spectrum as spectrum_module
    from species.spectrum import Spectrum

    key = make_key(
        spec.wavelength, spec.flux, np.asarray(spec.snr, dtype=float), spec.instrument,
        file_digest(mask_path), _module_digest(ccf_module), _module_digest(spectrum_module),
    )
    path = Path(cache_dir) / "rest_frame.pkl"
    hit = None if recompute else _load(path, key)
    if hit is not None:
        logger.info("Rest frame loaded from cache (RV = %.3f km/s)", hit["rv"])
        return Spectrum(
            wavelength=ccf_module.apply_doppler_correction(spec.wavelength, hit["rv"]),
            flux=spec.flux,
            snr=hit["snr"],
            instrument=spec.instrument,
            star_name=spec.star_name,
            rv=hit["rv"],
            header=spec.header,
            ccf_result=hit["ccf_result"],
            resolution=spec.resolution,
        )

    out = spec.to_rest_frame(mask_path)
    if out.rv is not None and out.ccf_result is not None:
        _store(path, key, {"rv": out.rv, "snr": out.snr, "ccf_result": out.ccf_result})
    return out


def cached_ew_measurement(
    measure, wavelength, flux, snr, linelist_path, cache_dir: Path | None, tag: str, *,
    enabled: bool = True, recompute: bool = False, **kwargs,
):
    """``measure`` (``species.ew.measure_equivalent_widths``) with an on-disk cache.

    ``tag`` names the entry (one per line list: ``"ew_fe"``, ``"ew_ab"``).
    ``kwargs`` are the measurement settings (resolution, vsini, vmac, ...) and
    are part of the key. Worker count changes execution only and is excluded.
    """
    from species import ew as ew_module

    if not enabled or cache_dir is None:
        return measure(wavelength, flux, snr, linelist_path, **kwargs)

    key = make_key(
        wavelength, flux, np.asarray(snr, dtype=float), file_digest(linelist_path),
        _module_digest(ew_module),
        sorted((k, repr(v)) for k, v in kwargs.items() if k != "n_workers"),
    )
    path = Path(cache_dir) / f"{tag}.pkl"
    hit = None if recompute else _load(path, key)
    if hit is not None:
        logger.info("Equivalent widths (%s) loaded from cache", tag)
        return hit

    results = measure(wavelength, flux, snr, linelist_path, **kwargs)
    _store(path, key, results)
    return results


def star_cache_dir(config, output_dir: Path | str | None, star_name: str = "") -> Path:
    """Cache directory of one star.

    ``<output_dir>/cache`` by default. With an explicit ``config.cache_dir``,
    which may be shared by a whole batch, each star gets its own subdirectory.
    """
    if getattr(config, "cache_dir", None) is not None:
        return Path(config.cache_dir) / (star_name or "unnamed")
    return Path(output_dir or config.output_dir) / "cache"
