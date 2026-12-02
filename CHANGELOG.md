# Changelog

## 4.7.0 — 2026-12-02

Gaia DR4 is the default source of the initial Teff/log g guess.

Minor rather than patch: the default changes which catalogue seeds the solver,
so the starting point (not the converged parameters) can differ from 4.6.0.

### Changed

- **Gaia DR4 is the default for the initial Teff/log g guess.**
  `estimate_initial_params` takes `gaia_release="DR4"` (default) or `"DR3"`.
  DR4 reads `teff`/`logg` of the nearest `gaiadr4.gaia_source` row within 5"
  from the ESA Gaia TAP archive (VizieR has no DR4); there is no fallback to
  DR3 values, and a failed query leaves the 2MASS colour relations or the
  defaults in charge. DR3 keeps the VizieR `I/355/gaiadr3` path
  (`tests/test_gaia_release.py`, with a live DR4 smoke test marked `network`).

## 4.6.0 — 2026-12-02

Parallel EW measurement, a coarse-then-fine CCF, and a bounded EW fit. The EW
fit changes results: EWs of previously unstable lines move, and the stellar
parameters of the affected stars by up to about 22 K / 0.03 dex.

Minor rather than patch: new options (`n_workers`, `ew_workers`, `full_grid`,
`ew_results`/`rv` on `Analyzer.run`) and a change in the numbers the pipeline
returns (EWs, parameters, and RVs at the ~0.005 km/s level).

### Fixed

- **EWs no longer jump under tiny rest-frame shifts.** Shifting a spectrum by
  0.005 km/s left the median EW unchanged but moved some lines by up to 36 mA
  (HARPS) and 21 mA (ESPRESSO) and flipped others between valid and rejected
  (HD 32564). The multi-Gaussian fit was unbounded, so weak neighbours (often
  noise dips) slid onto the target, turned into emission or collapsed, and the
  configuration ODR settled in depended on sub-pixel sampling; the error fit,
  restarted from the guess, flickered too. Now every centre stays within
  0.075 A of the minimum it was seeded on (target 0.10 A), amplitudes are
  absorption-only, widths are at least 1e-3 A, minima closer than two expected
  line sigmas are merged, the fit uses central differences, and the errors are
  the unweighted covariance at the weighted solution. Over four shifts of 0 to
  0.008 km/s the largest EW change is 0.25 mA (HARPS, was 80 mA) and 1.5 mA
  (ESPRESSO, was 21 mA), with no validity flips. Lines that a migrating
  neighbour used to split (e.g. Fe I 6301.51 on HARPS, 75 -> 113 mA) now get
  their full EW. Teff/log g/[Fe/H] of HD 32564 move by at most 22 K / 0.03 dex /
  0.01 dex, within their errors (`tests/test_ew_shift_stability.py`).

### Performance

- Measure independent EW lines in an ordered process pool. The keyword-only
  `n_workers` defaults to the CPU count capped at eight; one keeps measurement
  sequential. `Settings.ew_workers` controls both Fe and abundance line passes.
  Seeded Monte Carlo draws and line-list order are identical across worker counts.

- **Coarse-then-fine CCF.** `cross_correlate` (`species.ccf`) now searches
  `[-rv_range, rv_range]` on a 1 km/s coarse grid and refines at `rv_step`
  (0.05 km/s) within `±15` km/s of the coarse peak, padded by one coarse step.
  Both paths use identical fine-grid samples and fit the Gaussian within
  `±15` km/s of the fine-grid minimum, rather than over different search ranges.
  Falls back to the full fine grid for competing coarse peaks (within 10% in
  strength), a peak on the fine-window boundary, incomplete fit-window coverage,
  or grid-rounding differences. Pass `full_grid=True` to `cross_correlate` or
  `Spectrum.to_rest_frame` to evaluate the entire fine grid with the same local
  Gaussian fit. Tests require RV agreement within 1e-6 km/s and identical CCF
  samples and Gaussian parameters without fallback (`tests/test_ccf_coarse_fine.py`).

### Added

- `Analyzer.run(ew_results=..., rv=...)` reuses supplied Fe equivalent widths
  and a known radial velocity, skipping their measurement stages. A supplied RV
  corrects an observed spectrum once and preserves the original input object.
- The rest-frame/EW cache is opt-in with `Settings(use_cache=True)` or `--cache`
  for `analyze` and `ew-only`. Spectrum, line-list, mask, measurement code, and
  scientific settings still invalidate it; worker count does not. `--recompute`
  refreshes an enabled cache, and `--no-cache` disables cache reads and writes.

## 4.5.0 — 2026-11-30

A faster MOOG build, an on-disk rest-frame and EW cache, and reproducible
Monte Carlo errors. [Li/H] was off the solar scale, and the solvers ignored
`boundaries` (Broyden) and `hold` (simplex).

Minor rather than patch: new cache options (`--recompute`, `--no-cache`), and
the seeded error draws change which lines pass the EW-error cut relative to an
unseeded 4.4.1 run.

### Performance

- **Faster MOOG build.** `species install-moog` now builds moog17scat 61a65ab:
  `-O2 -ffp-contract=off`, the Barklem tables read from binary copies written
  by `barkbin`, no `rm`/`clear` shell-outs in silent mode, `$` edit
  descriptors that current gfortran accepts, and `expint` saving its cache (at
  -O2 its stack locals were garbage and `synth` died in `smooth`). Summaries,
  synth output and a full solar `Analyzer.run` are byte-identical to the old
  build (tests/test_moog_build_identity.py, 90 models; tests/test_run_identity.py),
  at about 2.7 to 4 times less CPU per `abfind` call.
- **One triangulation per atmosphere neighbourhood**, 128 cached neighbourhoods:
  an interpolation cache miss costs 4.6 ms instead of 22 ms.
- **Rest frame and EW cache.** The CCF rest frame and the measured EWs (Fe and
  abundance line lists) are stored in `<output_dir>/cache` and reused when the
  spectrum, line list, resolution, vsini/vmac, mask and measurement code are
  unchanged. `--recompute` (`Settings.recompute`) forces a recomputation;
  `--no-cache` (`use_cache=False`) neither reads nor writes. `ew-only` now
  passes the resolving power and vsini/vmac like `analyze`.

### Fixed

- **[Li/H] is on the solar scale.** The Li I 6707 doublet was added to
  `lines_ab.dat` without a solar Li value, so the abundance step reported
  A(Li) - 0 as [Li/H]. Li now has the Asplund et al. (2009) photospheric
  value (1.05), and an ion with no solar value gets NaN and a warning instead
  of a silent 0. Ion names map to elements by symbol, so vanadium ('VI') no
  longer maps to ''.

- **The solvers honour `boundaries` and `hold`.** The Broyden solver (the
  default) accepted `boundaries` and ignored it, so the analyzer's boundary
  override did nothing; the simplex ignored both `hold` and the Teff/log g/vt
  boundaries. Broyden now replaces its box rows by name; the simplex keeps held
  parameters at their start value (a held [Fe/H] is not iterated) and rejects
  trial points outside the box.

- **`read_mode="odr"` warns.** It was accepted and silently ran linregress (the
  ODR slope fit of the original was never ported); `Settings` now warns.

- **Monte Carlo error draws are seeded.** The EW error came from the unseeded
  global numpy generator and decides the ew_err/ew > 0.5 line cut, so two runs
  on one spectrum could fit different line sets (solar HARPS: Fe I 5811.91 in
  one run, out of the next). Each line now draws from a generator seeded by
  its wavelength, independent of global state, line order and worker; the same
  holds for the vsini MC error and the per-parameter solver's failure
  perturbation.

- **The abundance line list is written per star.** `determine_abundances` wrote
  `moog_ab_linelist.txt` to the shared `config.output_dir`, so in a batch each
  star overwrote the last one's list, and in a parallel batch a star could be
  analysed with another star's EWs. `Analyzer.run` now passes its own output
  directory.

- **Temporary MOOG files are removed.** The final atmosphere model
  (`species_model_*.atm`) and the `BroadeningFitter` synthesis line list were
  left in the temp directory after every analysis.

## 4.4.1 — 2026-11-27

### Fixed

- **Abundance lines get the line-width bound of the iron lines.** The
  abundance-list EW pass was called without resolution, vsini or vmac, so its
  width gate was always the fixed 0.10 A: a rotator analysed with a known vsini
  kept its Fe lines but lost almost every other element (HD 206860, vsini
  ~10.6 km/s: 2 Cr, 2 Ni, no Na/Mg/Si/Ca/Ti), and at R = 42-48k slow rotators
  lost abundance lines near the instrumental width. `determine_abundances` now
  takes and forwards `resolution`, `vsini`, `vmac`, and the analyzer passes them.

- **ESO Phase 3 1D spectra are read.** UVES science data products from the
  ESO archive (empty primary + one-row `SPECTRUM` table with `WAVE`, `FLUX`,
  `FLUX_REDUCED`, `QUAL`) failed with "unrecognized FITS format": the UVES
  reader only handed off to the WCS/array generic reader. The pipeline-reduced
  flux is used when present, flagged/non-finite pixels are dropped, nm are
  converted to Angstrom, and S/N comes from the `SNR` keyword. The generic
  reader takes the same path, so other Phase 3 products load too.

## 4.4.0 — 2026-11-26

### Added

- **Per-line table** (SPEC-8). Results now keep every measured line:
  wavelength, MOOG species code, excitation potential, log gf, EW, sigma_EW and
  the MOOG abfind abundance at the final atmosphere (NaN for a line that did not
  enter MOOG), with a `used` flag. `AnalysisResult.lines` / `line_records()`,
  a `LINES` HDU in `to_fits`, and a `<stem>_lines.dat` sidecar in `to_ascii`.
  Before, only the summary row was written and the EWs were lost. On the bundled
  solar HARPS spectrum: 270 lines, 230 with abfind abundances.

## 4.3.0 — 2026-11-24

MAROON-X spectra can be divided by the DRS masterflat blaze, and `species
analyze` writes its results again (it crashed at the end since 4.2.0).
Numbers from a run that finished are unchanged.

### Added

- **MAROON-X masterflat blaze** (SPEC-6). `Spectrum.from_maroonx(..., blaze=)`
  (or `MAROONX_BLAZE`, also through `from_fits` and the CLI) divides each order
  by the DRS masterflat blaze of the same fiber (`*_masterflat_*_blaze.hd5`,
  `blaze_blue`/`blaze_red`) before the polynomial envelope flattens what is
  left. On the public tau Cet sample the continuum ripple drops from 0.47% to
  0.11% (median per order). A response file, when given, still takes
  precedence. Header gains `BLAZE_APPLIED` and `N_ORDERS_DEBLAZED`.
- Real-file tests on the public MAROON-X DRS sample (tau Cet, EPRV data-standard
  tutorial), run when `MAROONX_SAMPLE` / `MAROONX_SAMPLE_BLAZE` point at the
  downloaded files.

### Fixed

- **`species analyze` crashed after the analysis and wrote no results file**
  (SPEC-7, since 4.2.0). `final_residuals` went into the results table as a
  4-vector column, which the fixed-width writer rejects. The table now carries
  it as `resid_ep_slope`, `resid_fe1_fe2`, `resid_feh_in_out`, `resid_rw_slope`,
  and unknown diagnostics are NaN (or "" for text) instead of object columns,
  so the FITS writer works too. `to_dict()` is unchanged.
- MAROON-X target names in SIMBAD form (`* tau Cet`) no longer become star
  names starting with `*_`.

## 4.2.0 — 2026-11-20

Abundances: Mn and Cu were overestimated (no hyperfine structure, a phantom and
two blended Mn lines), and the abundance table's Fe rows sat ~0.33 dex above the
fitted [Fe/H] (blend satellites fitted as separate lines). Both changed reported
numbers silently; Mn, Cu and table Fe from 4.1.0 and earlier should not be used.
Also: solver convergence diagnostics, a MAROON-X reader, and a working
`species install-moog`.

Minor rather than patch: abundances and their errors move.

### Wrong numbers, no error raised

- **Mn and Cu were overestimated (SPEC-2).** Their lines are hyperfine-split
  but went through MOOG `abfind` as single lines. They now go through MOOG
  `blends` with their HFS (and Cu isotopic) components from
  `data/linelists/hfs_mn_cu.dat`. The patterns come from the Gaia-ESO line list
  (Heiter et al. 2021), or from Kurucz for Mn I 5413.67, which Gaia-ESO lists
  unsplit. The total log gf and the wavelength of each line are unchanged. Two
  bad Mn lines were removed from `lines_ab.dat`. The first, 5255.380 (EP
  5.52 eV, log gf −8.78), took the EW of Mn I 5255.33 and returned
  A(Mn) ≈ 15.7. Sigma clipping hid it only when there were three or more lines.
  The second, 5505.866, is dominated by Fe I 5505.88 and gave +1.1 dex in the
  Sun. On the HARPS solar spectrum, at SPECIES' converged parameters, [Mn/H]
  went from +0.42 to −0.03 and [Cu/H] from +0.32 to +0.00. Mn I 5537.75 was then removed as well: Ti I 5537.85, of comparable
  strength, blends it, and it was the high outlier in the Sun and in a metal-rich
  G dwarf (+0.9 dex). With two Mn lines sigma clipping cannot reject it. Mn now
  rests on 5004.89, 5117.93, 5255.33, 5377.61 and 5413.67.

- **The abundance table's Fe sat 0.2–0.4 dex above the fitted [Fe/H]**
  (SPEC-4). On the HARPS Sun at the converged 5829/4.52/−0.00/0.70 it read
  Fe I +0.33, Fe II +0.34. Two causes. (1) `lines_ab.dat` carries
  synthesis-style component lists: satellites such as Fe I 5543.974
  (log gf −6.06) beside 5543.936 (−1.14), or Fe II entries at 10.4 eV. Each
  entry was measured as a line of its own. The Gaussian fit found the same
  feature for every one of them, MOOG returned +1 to +9 dex for the satellites,
  and the single 1.5σ clip kept enough of them to lift the mean. Same-species
  entries within 0.10 Å are now folded into one line: the strongest component
  (log gf − θχ at the star's Teff) carries the EW, with an effective
  log gf = log Σ gf·10^(−θΔχ). That is exact for a same-EP pair such as
  Na I 5688.19/5688.21, and a negligible change when the rest are satellites.
  It is applied to every element except the HFS lines. Fe I goes from 52
  entries to 41 features and Fe II from 15 to 10; Ti I and Cr I lose their
  satellites too. (2) The real Fe I lines of `lines_ab.dat` have log gf a median
  0.13 dex below linelist.dat's solar-calibrated values for the same
  transitions. The Fe I and Fe II rows therefore now come from the solver's
  final abfind, on the lines and EWs [Fe/H] was fitted on
  (`determine_abundances(..., fe_abfind=)`, passed by `Analyzer`). The
  abundance-list Fe lines remain only as a fallback. Results: on the Sun,
  Fe I +0.000 ± 0.005 (101 lines) and Fe II −0.015 ± 0.013. On a MAROON-X epoch
  fitted at [Fe/H] = 0.184 ± 0.050, Fe I +0.187 and Fe II +0.168; it was
  +0.387 and +0.576.

- **Abundance uncertainties are the measured line scatter / √n** (SPEC-4).
  They used to be a fixed 0.2/√n. The scatter is floored at 0.05 dex. With
  fewer than three lines, where it cannot be estimated, the old 0.2 dex per
  line is kept as the floor.

### Fixed

- **`species install-moog` produced a binary that only worked from
  /moog17scat** (SPEC-5). MOOG opens `Barklem.dat`/`BarklemUV.dat` via a path
  compiled in from `moogpath` in `Moog.f`/`Moogsilent.f` (`'/moog17scat'`).
  The installer now rewrites it to the install directory before `make`
  (prefixes over 58 characters are refused, the Fortran buffer is 60). No
  `/moog17scat` symlink needed.

### Added

- **Solver convergence diagnostics** (SPEC-1). `AtmosphericParameters` and
  `AnalysisResult.to_dict()` now carry `final_residuals` (EP slope, Fe I − Fe II,
  [Fe/H] derived − input, RW slope), `n_iters` (MOOG evaluations), `hit_iter_cap`,
  `last_moog_status` and `n_fe_lines_input`, for every solver. Unknown is None,
  never 0.

- **MAROON-X (Gemini-N) reader** (SPEC-3). `Spectrum.from_fits` (and so the CLI
  and `Analyzer.batch`) routes `*.hd5` pandas stores to `Spectrum.from_maroonx`:
  fiber 6, blue order 91 dropped, pixels masked by variance (not flux), edge
  trimming, S/N from flux/sqrt(var), R = 85000. The DRS wavelengths are
  **vacuum**; they are converted to air for the SPECIES line lists. The
  instrument response is optional (`response=` or `MAROONX_RESPONSE`); without
  it each order is flattened by a polynomial envelope. New extra:
  `pip install astro-species[maroonx]` (pandas, PyTables).

## 4.1.0 — 2026-08-24

Eight defects, all introduced by the v4 rewrite and none present in the
published Python-2 SPECIES. **Three of them changed reported numbers silently**,
so results produced with 4.0.x should be checked against the list below before
being relied on.

### Wrong numbers, no error raised

- **The instrumental profile was never applied.** `par_file.py` writes
  `gm 0.000` — no smoothing — on the understanding that the caller broadens in
  numpy, and the caller only ever applied macroturbulence and rotation. The
  instrumental width was therefore absorbed into the fitted `vsini`, making it a
  property of the spectrograph as much as of the star: at R = 48000 the
  instrumental FWHM is ~6.2 km/s, comparable to a slow rotator's vsini. **Any
  vsini from 4.0.x is an upper limit.** Restored per-instrument resolving powers
  and convolution in quadrature with vmac.

- **`hold` was ignored by the solver but honoured by the error model.**
  `hold=["gravity"]` returned a *freely fitted* log g reported with the
  uncertainty of a held one — a fabricated error bar in an output table. The
  Broyden solver now masks held parameters out of the Jacobian, the Newton step,
  the rank-1 update and the convergence norm.

- **σ(log g) was ~2× too small.** `err_dif` used the standard error of a pooled
  Fe I + Fe II mean (0.5/√(N_I+N_II) ≈ 0.038) where the original used the
  line-to-line *scatter* (0.10–0.15), with the SEM route explicitly commented
  out. `err_dif` drives log g through the polynomial transfer function.

- **`downhill_simplex` analysed every star at the starting metallicity.** The
  objective read `feh = feh0  # Updated below` and never updated it, so all
  MOOG calls ran at [Fe/H] = 0.0 by default and the abundance residual was
  dropped from the objective entirely. For a metal-poor star that propagates
  into log g through the ionisation balance. Not the default method, so most
  users are unaffected. [Fe/H] is now a fixed point at each trial.

### Failed loudly, or produced nothing

- **`Analyzer.batch(n_cores>1)` failed every star.** The worker was a function
  nested inside `batch`, which cannot be pickled, so every submit raised — and
  the CLI then wrote a full set of zero-filled result files. It also passed five
  of the spectrum's fields and dropped `rv`, `header` and `ccf_result`, so a
  worker would silently re-run the CCF on an already-corrected spectrum.

- **`species install-moog` verified nothing.** It ran the binary with empty
  input and checked that the string "MOOG" appeared in stdout — that it printed
  its banner. An installation with missing support files passes that and then
  returns abundances offset ~0.04 dex, because MOOG silently falls back to
  Unsöld van der Waals damping. Verification now interpolates a solar
  atmosphere, runs abfind, and requires a plausible A(Fe I). Missing support
  files now warn.

- **`__version__` was wrong.** pyproject said 4.0.4, `__init__` said 4.0.0, and
  the first test in the suite asserted 4.0.0a1 — so it was red, and nothing ran
  it. Now single-sourced from distribution metadata.

### Changed on purpose

- **The ATLAS9 grid ships as NetCDF, not a pickle** — 13.3 MB against 34.8 MB
  for bit-identical numbers, verified by round trip and by a byte-identical
  interpolated solar `.atm`. A pickle is unversioned, executes arbitrary code on
  load, and is readable only from a compatible Python. Adds a `netCDF4`
  dependency.

- **The EW line-width acceptance bound scales with the expected width.** It was
  a hardcoded 0.10 Å, which is vsini ≈ 6–7 km/s at 5500 Å — a moderate rotator
  lost most of its lines despite them being measured perfectly well. The bound
  is now built from the instrumental profile, rotation (Gray 2005 eq. 18.14) and
  macroturbulence. With no resolving power known it reproduces the old 0.10 Å
  exactly, so behaviour is unchanged for callers that cannot supply R.

  Measured with the same change on the sibling Julia implementation over 192
  Gaia FGK Benchmark Stars: median Fe lines per star 120 → 140, gained in 190
  and lost in 0; stars with too few lines to solve 25 → 12; |Δlog g| 0.195 →
  0.086 dex over the 118 stars converging in both runs.

- **CI exists.** This repository had none.

### Notes

- No API removals. `Spectrum` gains an optional `resolution` field and a
  `resolving_power` property; `measure_equivalent_widths` gains `resolution`,
  `vsini`, `vmac`, all defaulting to the previous behaviour.
- Minor version rather than patch: vsini, σ(log g) and line selection all move.
