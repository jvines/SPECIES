"""Equivalent width measurement via Gaussian fitting with Monte Carlo uncertainty.

Ported from EWComputation.py. For each spectral line:
1. Extract ±3 Å window around line center
2. Fit polynomial continuum (rejection threshold 1 - 1/SNR)
3. Fit Gaussian profile(s) via ODR (Orthogonal Distance Regression), one per
   detected minimum, each held near the minimum it was seeded on
4. Monte Carlo: sample 1000 times from fit covariance → EW distribution
5. Return 16th/50th/84th percentiles

Also provides ``create_moog_linelist()`` to filter EW results into MOOG input
format (ported from CalcParams.py ``create_linelist()``).
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import ascii as asc
from scipy import interpolate
from scipy.signal import convolve as scipy_convolve

try:
    from odrpack import odr_fit as _odr_fit
    _USE_ODRPACK = True
except ImportError:
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="scipy.odr.*deprecated", category=DeprecationWarning)
        import scipy.odr as _scipy_odr
    _USE_ODRPACK = False

logger = logging.getLogger(__name__)

# Monte Carlo sample count for EW uncertainty estimation
_N_MC_SAMPLES = 1000

# Window half-width in Angstroms around each line
_LINE_WINDOW = 3.0

# How far (A) a fitted Gaussian centre may move from the absorption minimum it
# was seeded on. Unbounded, a weak neighbour (often a noise dip) was free to
# slide across the window, flip to emission or park underneath the target line
# and take a share of its flux; which of several such configurations the
# optimiser landed in changed under input shifts of a few m/s, so the target EW
# jumped by tens of mA (HD 32564 HARPS: Fe I 6393.61 144.7 -> 113.4 mA for a
# 0.005 km/s shift). Neighbours keep 0.075 A, the tolerance the target already
# has to meet in the acceptance gate; the target gets 0.10 A so that a target
# pushed off its line still reaches, and fails, that gate instead of sitting
# on a bound.
_NEIGHBOUR_CENTRE_TOL = 0.075
_TARGET_CENTRE_TOL = 0.10
# Amplitude bounds (normalised flux): absorption only. Width bounds (A): a
# positive floor stops a component collapsing onto one pixel or turning its
# sign; the ceiling is far above any line and only keeps the box finite.
_AMP_BOUNDS = (-10.0, 0.0)
_SIGMA_BOUNDS = (1e-3, 10.0)
# Detected minima closer than this many expected line sigmas are one feature:
# two Gaussians that close are degenerate (the fit is rank deficient), and the
# split between them was arbitrary. The deepest is kept, the target always.
_MERGE_SIGMAS = 2.0


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass
class EWLineData:
    """Intermediate fit data for a single line, used for diagnostic plots.

    Stored on ``EWResult.line_data`` when the measurement succeeds.
    Carries everything needed to reproduce the original SPECIES line-fit
    plots (EWComputation.plot_lines).
    """

    wave: np.ndarray            # wavelength window
    flux_norm: np.ndarray       # continuum-divided flux (absorption below 0)
    flux_raw: np.ndarray        # raw flux before normalization
    continuum: np.ndarray       # evaluated continuum polynomial
    full_model: np.ndarray      # multi-Gaussian model evaluated on wave
    detected_lines: np.ndarray  # absorption line centers found in window
    gauss_params: tuple         # (amplitude, center, sigma) of target component
    gauss_errors: tuple         # (err_a, err_m, err_s)
    ew_dist: np.ndarray         # MC EW distribution (1000 samples)


@dataclass
class EWResult:
    """Equivalent width measurement for a single line."""

    wavelength: float
    ew: float  # mAngstrom (initial fit)
    ew_median: float  # mA (50th percentile of MC distribution)
    ew_err_plus: float  # mA (84th - 50th percentile)
    ew_err_minus: float  # mA (50th - 16th percentile)
    line_data: EWLineData | None = None

    @property
    def is_valid(self) -> bool:
        return self.ew != 0.0


@dataclass
class LineList:
    """A parsed line list with wavelengths and atomic data."""

    wavelengths: np.ndarray
    excitation_potential: np.ndarray
    loggf: np.ndarray
    atomic_number: np.ndarray
    ionization: np.ndarray

    @classmethod
    def from_file(cls, path: Path) -> LineList:
        """Read a SPECIES-format line list file."""
        data = np.genfromtxt(
            path, dtype=None, skip_header=2,
            names=("line", "excit", "loggf", "num", "ion"),
        )
        return cls(
            wavelengths=data["line"],
            excitation_potential=data["excit"],
            loggf=data["loggf"],
            atomic_number=data["num"],
            ionization=data["ion"],
        )


def mc_seed(wavelength: float) -> int:
    """Seed for a line's Monte Carlo draws: its wavelength in mA, so every line
    gets its own fixed stream and results do not depend on the order lines are
    processed in (or on which worker process measures them)."""
    return int(round(float(wavelength) * 1000.0))


# ---------------------------------------------------------------------------
# Gaussian fitting components
# ---------------------------------------------------------------------------

@dataclass
class SingleGaussian:
    """A single Gaussian absorption line profile."""

    a: float  # amplitude (negative for absorption)
    m: float  # center wavelength
    s: float  # sigma (width)
    err_a: float = 0.0
    err_m: float = 0.0
    err_s: float = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.a * np.exp(-(x - self.m) ** 2 / (2.0 * self.s ** 2))

    def ew(self, x: np.ndarray, cdelt: float) -> float:
        """Compute equivalent width in milli-Angstroms."""
        return -self.__call__(x).sum() * cdelt * 1000.0

    def ew_distribution(
        self,
        x: np.ndarray,
        cdelt: float,
        n_samples: int = _N_MC_SAMPLES,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Monte Carlo EW distribution from parameter uncertainties.

        Vectorized: computes all N samples in a single numpy broadcast
        operation instead of looping. ~50-100x faster than the original.

        ``rng`` defaults to a generator seeded from the line centre, so the
        same fit always gives the same distribution. It used to draw from the
        unseeded global numpy state: the EW error, and with it the
        ``ew_err / ew > 0.5`` cut in :func:`select_moog_lines`, changed from
        run to run, so two analyses of one spectrum could fit different line
        sets (seen on the solar HARPS spectrum: Fe I 5811.91 in or out).
        """
        if rng is None:
            rng = np.random.default_rng(mc_seed(self.m))
        dist_a = rng.normal(self.a, max(self.err_a, 1e-10), n_samples)
        dist_m = rng.normal(self.m, max(self.err_m, 1e-10), n_samples)
        dist_s = rng.normal(self.s, max(self.err_s, 1e-10), n_samples)

        # Shape: (n_samples, n_wavelengths) via broadcasting
        # dist_*[:, None] = (N, 1), x[None, :] = (1, M) → (N, M)
        profiles = dist_a[:, None] * np.exp(
            -(x[None, :] - dist_m[:, None]) ** 2 / (2.0 * dist_s[:, None] ** 2)
        )
        ew_arr = -profiles.sum(axis=1) * cdelt * 1000.0

        return ew_arr[np.isfinite(ew_arr)]


class MultiGaussian:
    """Multi-component Gaussian model for blended lines."""

    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self.components: list[SingleGaussian] = []

    def __call__(self, x: np.ndarray, *params: float) -> np.ndarray:
        y = np.zeros(x.size)
        for i in range(self.n_components):
            a, m, s = params[3 * i : 3 * i + 3]
            y += a * np.exp(-(x - m) ** 2 / (2.0 * s ** 2))
        return y

    def set_from_fit(self, params: np.ndarray, errors: np.ndarray) -> None:
        """Set components from ODR fit results."""
        self.components = []
        for i in range(self.n_components):
            self.components.append(
                SingleGaussian(
                    a=params[3 * i],
                    m=params[3 * i + 1],
                    s=params[3 * i + 2],
                    err_a=errors[3 * i],
                    err_m=errors[3 * i + 1],
                    err_s=errors[3 * i + 2],
                )
            )

    def closest_to(self, target_wl: float) -> int:
        """Index of the component closest to a target wavelength."""
        centers = np.array([c.m for c in self.components])
        return int(np.argmin(np.abs(centers - target_wl)))


# ---------------------------------------------------------------------------
# Per-line spectrum handling
# ---------------------------------------------------------------------------

class _LineWindow:
    """Spectrum window around a single spectral line for EW fitting.

    Handles continuum normalization, absorption line detection, and
    Gaussian fitting via ODR.
    """

    def __init__(
        self, line_wl: float, wavelength: np.ndarray, flux: np.ndarray, snr: float
    ) -> None:
        self.line_wl = line_wl
        self.wave = wavelength
        self.flux = flux.copy()
        if np.min(self.flux) < 0.0:
            self.flux -= np.min(self.flux)
        self.snr = max(snr, 20.0)
        self.rejt = 1.0 - 1.0 / self.snr
        self.flux_norm: np.ndarray | None = None

    def is_visible(self) -> bool:
        """Check that there are at least 5 pixels on each side of the line."""
        n_left = np.sum(self.wave <= self.line_wl)
        n_right = np.sum(self.wave >= self.line_wl)
        return n_left > 5 and n_right > 5

    def normalize(self, order: int = 2, n_passes: int = 5) -> np.poly1d:
        """Iterative polynomial continuum normalization."""
        x, y = self.wave, self.flux
        p = np.poly1d(np.polyfit(x, y, order))
        yfit = p(x)

        for _ in range(n_passes):
            with np.errstate(divide="ignore", invalid="ignore"):
                dif = np.concatenate([np.abs((y[:-1] - y[1:]) / y[:-1]), [1.0]])
            dif = np.nan_to_num(dif, nan=1.0, posinf=1.0, neginf=1.0)
            mask = ((y - yfit * self.rejt) > 0) & (dif < 0.1)
            if np.sum(mask) < order + 1:
                break
            p = np.poly1d(np.polyfit(x[mask], y[mask], order))
            yfit = p(x)

        continuum = p(x)
        if np.any(continuum <= 0):
            self.flux_norm = np.zeros_like(y)
        else:
            self.flux_norm = y / continuum - 1.0

        return p

    def find_absorption_lines(
        self, flux_threshold: float = 0.04, width: float = 2.0
    ) -> np.ndarray:
        """Detect absorption line centers in normalized spectrum."""
        if self.flux_norm is None:
            self.normalize()

        y = self.flux_norm
        x = self.wave
        kernel = [1, 0, -1]
        dy = scipy_convolve(y, kernel, mode="valid")
        s = np.sign(dy)
        dds = scipy_convolve(s, kernel, mode="valid")

        candidates = np.where(dy < 0)[0] + len(kernel) - 1
        line_inds = sorted(set(candidates) & set(np.where(dds == 2)[0] + 1))

        if flux_threshold is not None and len(line_inds) > 0:
            line_inds = np.array(line_inds)
            line_inds = line_inds[y[line_inds] < -flux_threshold]

        # Group consecutive indices and pick the deepest
        if len(line_inds) == 0:
            return np.array([])

        groups = np.split(line_inds, np.where(np.diff(line_inds) != 1)[0] + 1)
        centers = np.array([g[np.argmin(y[g])] for g in groups if len(g) > 0])

        # Filter by distance from target line
        if width is not None and len(centers) > 0:
            near = np.abs(x[centers] - self.line_wl) <= width
            centers = centers[near]

        return x[centers] if len(centers) > 0 else np.array([])

    def make_guess(self, lines: np.ndarray) -> list[float]:
        """Generate initial Gaussian parameters for ODR fitting."""
        if self.flux_norm is None:
            self.normalize()
        tck = interpolate.UnivariateSpline(self.wave, self.flux_norm, s=0, k=5)
        guess = []
        for wl in lines:
            guess.extend([float(tck(wl)), wl, 0.05])
        return guess

    def fit_gaussian(
        self,
        lines: np.ndarray,
        guess: list[float],
        exclude_wls: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit multi-component Gaussian via ODR.

        Returns (params, errors) arrays of length 3*n_components.
        """
        if self.flux_norm is None:
            self.normalize()

        x = self.wave.copy()
        y = self.flux_norm.copy()

        # Apply distance-based weights centered on target line
        valid = y > -1.0
        xv, yv = x[valid], y[valid]

        # Mask excluded wavelengths
        if exclude_wls is not None and len(exclude_wls) > 0:
            keep = np.ones(len(xv), dtype=bool)
            for ewl in exclude_wls:
                keep &= np.abs(xv - ewl) > 0.15
            xv, yv = xv[keep], yv[keep]

        weights = np.ones(len(xv))
        for dist, w in [(0.05, 0.9), (0.10, 0.75), (0.15, 0.6), (0.20, 0.5), (1.0, 0.2)]:
            far = np.abs(xv - self.line_wl) > dist
            weights[far] = w
        weights /= weights.sum()

        n_comp = len(lines)
        mg = MultiGaussian(n_comp)

        if _USE_ODRPACK:
            # odrpack API: f(x, beta) — note argument order
            def model_func(x_, beta):
                return mg(x_, *beta)

            lower, upper = _component_bounds(np.asarray(lines, float), self.line_wl)
            beta0 = np.clip(np.asarray(guess, float), lower + 1e-9, upper - 1e-9)

            # Weighted fit for parameters, bounded (see _component_bounds).
            # Central differences: forward ones cannot step past a bound, and
            # ODRPACK then stops on a "numerical error" (info 6xxxx) mid-fit.
            # It can still report that error AFTER the parameters converged:
            # on HD 32564 they were identical to those of the same spectrum
            # shifted by 5 m/s, where the fit ended cleanly. Rejecting them, or
            # restarting (which resets the ODR x-deltas and wanders off), is
            # what would make the EW jump, so finite parameters are kept.
            out_w = _odr_fit(
                model_func, xv, yv, beta0, weight_y=weights,
                bounds=(lower, upper), diff_scheme="central",
            )
            if not np.all(np.isfinite(out_w.beta)):
                raise RuntimeError(f"ODR fit failed: {out_w.stopreason}")
            params = out_w.beta

            # Errors: covariance of the unweighted problem evaluated AT the
            # weighted solution (no iterations). A separate unweighted fit
            # started from the guess, as before, could settle in a different
            # local minimum (or stop at the iteration limit), so the errors and
            # the err > 0.12 / err/EW > 0.5 cuts flickered under 0.005 km/s
            # shifts of the input spectrum. Parameters pinned on a bound, and
            # the centre and width of a component whose amplitude went to
            # zero, are held fixed: they are not identified, and leaving them
            # free makes the covariance singular (all errors returned as 0).
            fixed = _pinned_parameters(params, lower, upper)
            out_u = _odr_fit(
                model_func, xv, yv, params, maxit=0, fix_beta=fixed,
                diff_scheme="central",
            )
            errors = out_u.sd_beta
        else:
            # Fallback: scipy.odr (deprecated but functional)
            def model_func_scipy(beta, x_):
                return mg(x_, *beta)

            func = _scipy_odr.Model(model_func_scipy)

            data_w = _scipy_odr.Data(x=xv, y=yv, we=weights)
            odr_w = _scipy_odr.ODR(data_w, func, beta0=guess)
            out_w = odr_w.run()
            params = out_w.beta

            data_u = _scipy_odr.Data(x=xv, y=yv)
            odr_u = _scipy_odr.ODR(data_u, func, beta0=params, maxit=0)
            out_u = odr_u.run()
            errors = out_u.sd_beta

        return params, errors

    @property
    def cdelt(self) -> float:
        """Mean pixel spacing in Angstroms."""
        return float(np.mean(np.diff(self.wave)))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def measure_equivalent_widths(
    wavelength: np.ndarray,
    flux: np.ndarray,
    snr: float | np.ndarray,
    linelist_path: Path,
    make_plots: bool = False,
    output_dir: Path | None = None,
    resolution: float = 0.0,
    vsini: float = 0.0,
    vmac: float = 0.0,
    *,
    n_workers: int | None = None,
) -> list[EWResult]:
    """Measure equivalent widths for all lines in a line list.

    Parameters
    ----------
    wavelength
        Wavelength array (1D or 2D for echelle orders).
    flux
        Flux array matching wavelength shape.
    snr
        Signal-to-noise ratio (scalar or per-order array).
    linelist_path
        Path to line list file with 'WL' column.
    make_plots
        Generate diagnostic plots (saved to output_dir).
    output_dir
        Directory for output files and plots.
    resolution
        Resolving power R. Sets the expected line width, and with it the upper
        bound on an acceptable fit. 0.0 keeps the old fixed 0.10 A bound.
    vsini, vmac
        Known rotational and macroturbulent velocities (km/s). Pass them for a
        rotator: a broadened line has the same equivalent width spread over more
        pixels, and without them it is rejected for being wide rather than for
        being badly measured.
    n_workers
        Processes used to measure independent lines. Defaults to the CPU count
        capped at eight. Set to one for sequential measurement. Results retain
        line-list order and the same per-line Monte Carlo seeds.

    Returns
    -------
    list[EWResult]
        One result per line in the line list.
    """
    if n_workers is None:
        n_workers = min(os.cpu_count() or 1, 8)
    if not isinstance(n_workers, int) or isinstance(n_workers, bool) or n_workers < 1:
        raise ValueError("n_workers must be a positive integer or None")

    lines_table = asc.read(linelist_path, comment="-")
    line_wavelengths = lines_table["WL"]

    tasks = []
    is_echelle = wavelength.ndim > 1

    for wl in line_wavelengths:
        wave_window, flux_window, snr_local = _extract_window(
            wavelength, flux, snr, float(wl), _LINE_WINDOW, is_echelle
        )

        tasks.append((float(wl), wave_window, flux_window, snr_local,
                      resolution, vsini, vmac))

    if n_workers == 1 or len(tasks) < 2:
        return [_measure_line_task(task) for task in tasks]
    # Send only each line's window, not a full spectrum per submitted line.
    # map preserves input order even when fits finish in a different order.
    with ProcessPoolExecutor(max_workers=min(n_workers, len(tasks))) as pool:
        return list(pool.map(_measure_line_task, tasks))


def _measure_line_task(task: tuple) -> EWResult:
    """Picklable line worker shared by the sequential and process-pool paths."""
    wl, wave, flux, snr, resolution, vsini, vmac = task
    if wave is None or len(wave) == 0:
        return EWResult(wavelength=wl, ew=0, ew_median=0, ew_err_plus=0, ew_err_minus=0)
    return _measure_single_line(wl, wave, flux, snr, resolution, vsini, vmac)


def select_moog_lines(
    ew_results: list[EWResult],
    linelist: LineList,
    ew_min: float = 10.0,
    ew_max: float = 150.0,
    max_relative_error: float = 0.5,
) -> list[tuple[int, float]]:
    """Apply the MOOG input quality cuts to measured EWs.

    Returns ``(linelist_index, ew_mA)`` for every line that passes, in the
    order of ``ew_results``. Shared by :func:`create_moog_linelist` and the
    hyperfine-structure path in :mod:`species.abundances`, so both apply
    identical cuts.
    """
    selected: list[tuple[int, float]] = []
    for ew_res in ew_results:
        if not ew_res.is_valid:
            continue

        # Original SPECIES uses the direct Gaussian fit EW (column 2),
        # not the MC median (column 3), for MOOG input
        ew = ew_res.ew
        ew_err = max(ew_res.ew_err_plus, ew_res.ew_err_minus)

        if not (ew_min <= ew <= ew_max):
            continue
        if ew_err <= 0 or ew_err / ew > max_relative_error:
            continue

        # Find matching line in the atomic line list
        idx = np.where(linelist.wavelengths == ew_res.wavelength)[0]
        if len(idx) != 1:
            continue
        selected.append((int(idx[0]), ew))
    return selected


def create_moog_linelist(
    ew_results: list[EWResult],
    linelist: LineList,
    output_path: Path,
    ew_min: float = 10.0,
    ew_max: float = 150.0,
    max_relative_error: float = 0.5,
) -> tuple[int, int]:
    """Filter EW results and write MOOG-format line list.

    Returns (n_fe_i, n_fe_ii) line counts.

    Ported from CalcParams.py ``create_linelist()``.
    """
    n_fe_i = 0
    n_fe_ii = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = select_moog_lines(ew_results, linelist, ew_min, ew_max, max_relative_error)

    with open(output_path, "w") as f:
        f.write(f" {output_path.stem}\n")

        for idx, ew in selected:
            ion = linelist.ionization[idx]
            if ion == 26.0:
                n_fe_i += 1
            elif ion == 26.1:
                n_fe_ii += 1

            f.write(
                f"  {linelist.wavelengths[idx]:7.2f}"
                f"    {ion:4.1f}"
                f"       {linelist.excitation_potential[idx]:5.2f}"
                f"     {linelist.loggf[idx]:6.3f}"
                f"                       {ew:7.4f}\n"
            )

    return n_fe_i, n_fe_ii


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_window(
    wavelength: np.ndarray,
    flux: np.ndarray,
    snr: float | np.ndarray,
    line_wl: float,
    half_width: float,
    is_echelle: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, float]:
    """Extract wavelength window around a line, handling echelle orders."""
    if not is_echelle:
        mask = (wavelength > line_wl - half_width) & (wavelength < line_wl + half_width)
        if np.sum(mask) == 0:
            return None, None, 0.0
        snr_val = float(snr) if not hasattr(snr, "__len__") else float(snr)
        return wavelength[mask], flux[mask], min(snr_val, 500.0)

    # Echelle: find the best order
    coords = np.where(
        (wavelength > line_wl - half_width) & (wavelength < line_wl + half_width)
    )
    if coords[0].size == 0:
        return None, None, 0.0

    orders = np.unique(coords[0])
    if len(orders) > 1:
        # Pick order where line is most centered (both edges within window)
        best_order = orders[0]
        best_score = -1
        for o in orders:
            w = wavelength[o]
            nonzero = w[w != 0]
            if len(nonzero) == 0:
                continue
            score = 0
            if nonzero[0] < line_wl - half_width:
                score += 1
            if nonzero[-1] > line_wl + half_width:
                score += 1
            if score > best_score:
                best_score = score
                best_order = o
        order_mask = coords[0] == best_order
        pix = coords[1][order_mask]
    else:
        pix = coords[1]

    order = orders[0] if len(orders) == 1 else best_order
    wave_w = wavelength[order, pix]
    flux_w = flux[order, pix]

    snr_val = snr[order] if hasattr(snr, "__len__") and len(snr) > order else float(snr)
    if hasattr(snr_val, "__len__"):
        snr_val = float(snr_val[0])

    return wave_w, flux_w, min(float(snr_val), 500.0)


# Gray (2005) eq. 18.14 at limb darkening eps = 0.6: the rotational profile has
# FWHM = 1.5587 * vsini. (The commonly quoted 1.35 is the width recovered by
# fitting a GAUSSIAN to a rotational profile, which is a different number.)
_ROT_FWHM_PER_VSINI = 1.5587
_FWHM_TO_SIGMA = 1.0 / 2.3548200450309493
_C_KMS = 299792.458


def expected_line_sigma(
    line_wl: float,
    resolution: float = 0.0,
    vsini: float = 0.0,
    vmac: float = 0.0,
) -> float:
    """Expected Gaussian sigma (A) of a line from instrument and star.

    Instrumental profile, rotation and macroturbulence added in quadrature.
    Returns 0.0 when nothing is known, which callers read as "fall back to the
    old fixed bound".
    """
    sigma_inst = line_wl * _FWHM_TO_SIGMA / resolution if resolution > 0 else 0.0
    sigma_rot = _ROT_FWHM_PER_VSINI * _FWHM_TO_SIGMA * (vsini / _C_KMS) * line_wl
    sigma_mac = (vmac / _C_KMS) * line_wl
    return float(np.sqrt(sigma_inst**2 + sigma_rot**2 + sigma_mac**2))


def _max_line_sigma(
    line_wl: float, resolution: float, vsini: float, vmac: float
) -> float:
    """Upper bound on an acceptable fitted line width.

    The gate was a hardcoded ``comp.s > 0.10`` A. That is not a rotation gate,
    it is a joint (EW, depth, wavelength, broadening) gate, and it bites twice:

      * a rotating star is rejected for being WIDE. 0.10 A at 5500 A is
        vsini ~ 6-7 km/s -- so any moderate rotator loses most of its lines,
        having been measured perfectly well.
      * at R = 42000 and 6800 A the instrumental sigma alone is 0.069 A, so the
        cap is only 1.45x the instrumental width before any stellar broadening.

    Scaling it to the width actually expected recovered a median 120 -> 140 Fe
    lines per star over 192 Gaia FGK Benchmark Stars (gained in 190, lost in 0),
    halved the stars with too few lines to solve (25 -> 12), and moved
    |d log g| from 0.195 to 0.086 dex on the 118 stars converging in both runs.

    With nothing known (resolution = vsini = vmac = 0) this returns the original
    0.10 A, so behaviour is unchanged for callers that cannot supply R.
    """
    sigma_exp = expected_line_sigma(line_wl, resolution, vsini, vmac)
    return max(0.10, 2.5 * sigma_exp)


def _component_bounds(
    centres: np.ndarray, target_wl: float
) -> tuple[np.ndarray, np.ndarray]:
    """Box bounds for the (a, m, s) triplets of a multi-Gaussian fit.

    Each centre may move ``_NEIGHBOUR_CENTRE_TOL`` from where it was detected;
    the component seeded closest to the target line gets ``_TARGET_CENTRE_TOL``.
    """
    tol = np.full(centres.size, _NEIGHBOUR_CENTRE_TOL)
    if centres.size:
        tol[int(np.argmin(np.abs(centres - target_wl)))] = _TARGET_CENTRE_TOL
    lower = np.empty(3 * centres.size)
    upper = np.empty(3 * centres.size)
    lower[0::3], upper[0::3] = _AMP_BOUNDS
    lower[1::3], upper[1::3] = centres - tol, centres + tol
    lower[2::3], upper[2::3] = _SIGMA_BOUNDS
    return lower, upper


def _pinned_parameters(
    beta: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Mask of parameters on a bound, plus (m, s) of zero-amplitude components."""
    tol = 1e-9 * np.maximum(1.0, np.abs(beta))
    pinned = (beta - lower <= tol) | (upper - beta <= tol)
    dead = pinned[0::3] & (np.abs(beta[0::3]) <= tol[0::3])
    pinned[1::3] |= dead
    pinned[2::3] |= dead
    return pinned


def _merge_close_minima(
    detected: np.ndarray,
    line_wl: float,
    wave: np.ndarray,
    flux_norm: np.ndarray,
    min_sep: float,
) -> np.ndarray:
    """Drop detected minima closer than ``min_sep`` to a deeper kept one.

    The target (the entry at ``line_wl``) is always kept; the rest are taken
    deepest first. Minima that close cannot be fitted as separate Gaussians
    (the ODR problem is rank deficient), and on a noisy, finely sampled
    spectrum the detector returns runs of them 0.04 A apart.
    """
    if min_sep <= 0 or len(detected) < 2:
        return detected
    detected = np.sort(np.asarray(detected, dtype=float))
    depth = np.interp(detected, wave, flux_norm)
    kept = [int(np.argmin(np.abs(detected - line_wl)))]
    for i in np.argsort(depth, kind="stable"):
        if all(abs(detected[i] - detected[j]) >= min_sep for j in kept):
            kept.append(int(i))
    return np.sort(detected[kept])


def _measure_single_line(
    line_wl: float,
    wave: np.ndarray,
    flux: np.ndarray,
    snr: float,
    resolution: float = 0.0,
    vsini: float = 0.0,
    vmac: float = 0.0,
) -> EWResult:
    """Measure equivalent width for a single spectral line."""
    zero = EWResult(wavelength=line_wl, ew=0, ew_median=0, ew_err_plus=0, ew_err_minus=0)

    try:
        lw = _LineWindow(line_wl, wave, flux, snr)

        if not lw.is_visible():
            logger.debug("Line %.2f not visible", line_wl)
            return zero

        cont_poly = lw.normalize()
        if lw.flux_norm is None or np.all(np.isnan(lw.flux_norm)):
            return zero

        # Remove infinities
        valid = np.isfinite(lw.flux_norm)
        if not np.any(valid):
            return zero

        # Find absorption lines near target
        detected = lw.find_absorption_lines(flux_threshold=0.04, width=2.0)

        # Ensure target line is in the list
        if len(detected) == 0 or not np.any(np.abs(detected - line_wl) < 0.1):
            detected = np.sort(np.append(detected, line_wl))

        # Remove duplicates near target
        if len(np.where(np.abs(detected - line_wl) <= 0.10)[0]) > 1:
            detected = detected[np.abs(detected - line_wl) > 0.10]
            detected = np.sort(np.append(detected, line_wl))

        # Merge minima too close to fit as separate components.
        detected = _merge_close_minima(
            detected, line_wl, lw.wave, lw.flux_norm,
            _MERGE_SIGMAS * expected_line_sigma(line_wl, resolution, vsini, vmac),
        )

        # Fit Gaussian
        guess = lw.make_guess(detected)
        try:
            params, errors = lw.fit_gaussian(detected, guess)
        except (RuntimeError, ValueError):
            # Retry with only lines close to target
            close = detected[np.abs(detected - line_wl) <= 1.0]
            far = detected[np.abs(detected - line_wl) > 1.0]
            if len(close) == 0:
                close = np.array([line_wl])
            guess = lw.make_guess(close)
            params, errors = lw.fit_gaussian(close, guess, exclude_wls=far)
            detected = close

        mg = MultiGaussian(len(detected))
        mg.set_from_fit(params, errors)
        idx = mg.closest_to(line_wl)
        comp = mg.components[idx]

        # Quality checks. The width bound scales with the line width actually
        # expected for this instrument and star rather than sitting at 0.10 A.
        sigma_max = _max_line_sigma(line_wl, resolution, vsini, vmac)
        if (
            abs(comp.m - line_wl) > 0.075
            or comp.a > 0
            or comp.a < -1
            or comp.s > sigma_max
            or any(e > 0.12 for e in [comp.err_a, comp.err_m, comp.err_s])
        ):
            # Retry with only the target line
            if len(detected) > 1:
                far = detected[np.abs(detected - line_wl) > 0.15]
                guess = lw.make_guess(np.array([line_wl]))
                params, errors = lw.fit_gaussian(
                    np.array([line_wl]), guess, exclude_wls=far
                )
                mg = MultiGaussian(1)
                mg.set_from_fit(params, errors)
                idx = 0
                comp = mg.components[0]

                if (
                    abs(comp.m - line_wl) > 0.075
                    or comp.a > 0
                    or comp.a < -1
                    or comp.s > sigma_max
                    or any(e > 0.15 for e in [comp.err_a, comp.err_m, comp.err_s])
                ):
                    logger.debug("Line %.2f: incorrect fit after retry", line_wl)
                    return zero
            else:
                logger.debug("Line %.2f: incorrect fit", line_wl)
                return zero

        # Compute EW and MC distribution
        x_valid = lw.wave[valid] if not np.all(valid) else lw.wave
        cdelt = lw.cdelt
        ew_value = comp.ew(x_valid, cdelt)
        ew_dist = comp.ew_distribution(x_valid, cdelt, rng=np.random.default_rng(mc_seed(line_wl)))

        if len(ew_dist) == 0:
            return EWResult(
                wavelength=line_wl, ew=ew_value,
                ew_median=ew_value, ew_err_plus=0, ew_err_minus=0,
            )

        p16, p50, p84 = np.percentile(ew_dist, [16, 50, 84])

        logger.debug(
            "Line %.2f: a=%.2f, mu=%.1f, s=%.3f, EW=%.2f",
            line_wl, comp.a, comp.m, comp.s, ew_value,
        )

        # Build line data for diagnostic plots
        line_data = EWLineData(
            wave=lw.wave,
            flux_norm=lw.flux_norm,
            flux_raw=lw.flux,
            continuum=cont_poly(lw.wave),
            full_model=mg(lw.wave, *params),
            detected_lines=detected,
            gauss_params=(comp.a, comp.m, comp.s),
            gauss_errors=(comp.err_a, comp.err_m, comp.err_s),
            ew_dist=ew_dist,
        )

        return EWResult(
            wavelength=line_wl,
            ew=ew_value,
            ew_median=p50,
            ew_err_plus=p84 - p50,
            ew_err_minus=p50 - p16,
            line_data=line_data,
        )

    except Exception:
        logger.debug("Line %.2f: measurement failed", line_wl, exc_info=True)
        return zero
