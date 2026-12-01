# Parallel equivalent widths and reusable preprocessing

Implement on `perf/parallel-ew-cache`; commit only, without pushing or merging.

## Plan

1. Add regression tests using the existing seeded line-spectrum fixture. Require
   byte-identical complete EW results with one and two workers, retaining line
   order, missing lines, and both scalar and echelle S/N handling. Check the
   automatic worker cap and invalid worker counts.
2. Add an ordered process pool to `measure_equivalent_widths`, passing only
   extracted windows to a module-level worker. A keyword-only `n_workers=None`
   uses the CPU count capped at eight; one keeps sequential measurement.
3. Add Analyzer integration tests with the expensive atmospheric solve stubbed.
   Verify precomputed EWs skip the Fe measurement, supplied RV skips CCF but
   applies its Doppler correction, corrected spectra are not shifted twice,
   zero RV is accepted, and input spectra are not mutated.
4. Reuse the existing hashed cache, make it opt-in in Settings and the CLI,
   preserve existing invalidation/recompute behavior, and test full Analyzer
   results on a cache hit with measurement spies. Worker count is execution
   policy, not a scientific cache dependency.
5. Update README examples and CHANGELOG [Unreleased]. Run the focused tests,
   lint changed files, review the diff, and commit in reviewable units.

## Validation

Use `~/.local/bin/uv run --no-project --python 3.12 --with-editable '.[test]'
pytest ...` in this worktree. Do not run MOOG builds or Docker. Back up existing
files beside their originals before edits. Keep backup files untracked and
stage only the explicit implementation, tests, and documentation paths.
