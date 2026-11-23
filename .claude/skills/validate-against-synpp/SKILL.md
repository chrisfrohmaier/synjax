---
name: validate-against-synpp
description: Compare synjax spectra with SYN++ output and record the result. Use whenever the user mentions running SYN++, has .dat output from SYN++, asks whether synjax matches SYN++, or after any change to the physics in src/synjax (opacity, geometry, blackbody, transfer) that could change the spectrum.
---

# Validating synjax against SYN++

SYN++ is the reference. synjax should match it closely for the same settings, apart from the deliberate changes listed under "Differences from SYN++" in `docs/PLAN.md`.

## Setup on this machine

- SYN++ binary: `~/local/bin/syn++` (built from ES in `~/astro_dev/synapps_stuff/build/es/`; C++ source in `src/libes/ES_Synow_*.cc`).
- Atomic data: `~/local/share/es/lines/line.kurucz.*.fits` and `~/local/share/es/refs.dat`.
- Python: always the project venv, `.venv/bin/python`. Never conda or system Python.

## Steps

1. **Settings.** Each test has a YAML config in `validation/synpp/` and the same parameters in the comparison scripts. SYN++ uses 1000 km/s and 1000 K; synjax uses km/s and K. Keep `v_ref` equal to `v_min` for the exponential profile. Control files need `setups:` as a list (`- a0: ...`), not a `setup:` block.
2. **Run SYN++** (0.2 s each):
   ```bash
   cd validation/synpp
   ~/local/bin/syn++ si2_test.yaml > si2.dat
   ~/local/bin/syn++ si2_continuum.yaml > si2_cont.dat
   ```
   Output columns: wavelength, flux, error.
3. **Compare** (from `validation/synpp/`, with `MPLBACKEND=Agg` when not interactive):
   - `../../.venv/bin/python compare_synpp.py`: synjax with its own (placeholder) lines. Differences here are mostly atomic data.
   - `../../.venv/bin/python compare_synpp_linelist.py`: synjax on SYN++'s own Si II line list. **This is the test of the physics.** Last result: max 0.016, rms 0.004.
   - `../../.venv/bin/python fit_bias.py`: fits synjax to the SYN++ spectrum and prints how far each parameter moves. Speeds matter most; last result v_phot +99 km/s, v_min -2 km/s.
4. **Explain any difference** before changing code. Check in this order:
   - atomic data (synjax lines against the SYN++ line list; the FITS files give vacuum wavelengths, `refs.dat` gives air);
   - reference line (`refs.dat` against `SI2_REF`), which gives a constant factor in optical depth;
   - physics: run `decompose_synpp.py`. It uses `synpp_port.py`, a NumPy port of SYN++ that matches it to 4e-5, and switches SYN++'s features off one at a time. To test a new idea, add a switch to the port first, check the port still matches SYN++ with defaults, then compare;
   - soft-edge width (try 50 and 400 km/s; the gap should shrink as width falls);
   - grid resolution (`n_inner`, `n_outer` against SYN++ `p_size`, `bin_width`, `v_size`, `mu_size`). Check SYN++ itself is converged by rerunning it on finer grids.
5. **Record** the result as a new row in the "Validation log" in `docs/PLAN.md`: date, test, largest difference, notes (including fit biases). If synjax now departs from SYN++ on purpose, add or update a row in "Differences from SYN++" with what, why and the size of the effect.

## Adding a test

For a new ion or feature, copy the Si II config, change `ions`, the parameter lists and the reference line, extend `compare_synpp_linelist.py` (or add a script beside it) to read that ion's line file, and add a row to the validation log. If the port needs new physics (several ions, a warping polynomial), port it from the ES source and check the port against SYN++ before using it to diagnose synjax.
