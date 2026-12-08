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

1. **Settings.** Each test has a YAML config in `validation/synpp/`; `compare_synpp.py` reads every parameter and setting from it (`read_control`), converting SYN++'s 1000 km/s and 1000 K to km/s and K. log_tau is the depth at the file's `opacity: v_ref` in both codes, so pass that `v_ref` to `spectrum` in any other script (`compare_synpp.py` exposes it as `kw`). Control files need `setups:` as a list (`- a0: ...`), not a `setup:` block. `flatten: Yes` needs no continuum run; `flatten: No` compares SYN++'s units and warping polynomial with `spectrum(..., flatten=False)`.
2. **Run SYN++** (0.2 s each):
   ```bash
   cd validation/synpp
   ~/local/bin/syn++ si2_test.yaml > si2.dat
   ~/local/bin/syn++ si2_continuum.yaml > si2_cont.dat
   ~/local/bin/syn++ fe2_test.yaml > fe2.dat            # Fe II, 1.2 s
   ~/local/bin/syn++ fe2_continuum.yaml > fe2_cont.dat
   ```
   Output columns: wavelength, flux, error.
3. **Compare** (from `validation/synpp/`, with `MPLBACKEND=Agg` when not interactive):
   - `../../.venv/bin/python compare_synpp.py [si2|fe2] [min_strength]`: synjax with SYN++'s atomic data, binned. **This is the main test.** Last results (2026-12-08, `source="full"`, 50 km/s edges): Si II max 0.009 (rms 0.002); Fe II max 0.015 (rms 0.003).
   - `compare_synpp.py demo_flat [tau_min]` and `demo_warp`: twelve ions (ES's Type Ia demo; about 40 s). Last results (2026-12-08): max 0.020, rms 0.007, synjax 0.0045 high on average from the soft edge at v_min = v_phot (moving v_min 100 km/s lower removes it); unflattened agrees as well as flattened, to SYN++'s 1e-3 cached blackbody. `fit_bias.py` handles one ion only.
   - `../../.venv/bin/python fit_bias.py [si2|fe2]`: fits synjax to the SYN++ spectrum and prints how far each parameter moves. Speeds matter most; last results Si II v_phot +3, v_min +2 km/s; Fe II v_phot -42, v_min -223 km/s. With v_min = v_phot, v_min trades off against log_tau and is weakly pinned, so judge v_min with the detached tests (Fe II takes about 15 minutes on CPU).
   - Detached shell (v_min = 13,000 > v_phot): `si2_detached`, `fe2_detached`, and `*_detached_fine` (SYN++ on a 10 km/s grid, `v_size: 3000`). Use the fine runs to judge anything about v_min or v_max edges: SYN++'s default grid places v_min only to 293 km/s. `fit_bias.py TEST WIDTH` fits with a given soft-edge width; `edge_smoothness.py` checks the gradient in v_min for wiggles. Last results (2026-11-27): fitted v_min bias +199 (Si II), +208 (Fe II) km/s at 200 km/s edges; +65, -5 at 50 km/s (now the default); gradient smooth down to about 25 km/s.
4. **Explain any difference** before changing code. Check in this order:
   - atomic data: rerun with `min_strength` 1e-6 to rule out the load-time cut; check the same ion code and window (`line_window`). The FITS files give vacuum wavelengths and `refs.dat` gives air; both codes use them as they stand;
   - binning: compare `position="centre"` and `"weighted"`, and `bin_width=None` (one bin per line);
   - physics: run `decompose_synpp.py`. It uses `synpp_port.py`, a NumPy port of SYN++ that matches it to 4e-5, and switches SYN++'s features off one at a time. To test a new idea, add a switch to the port first, check the port still matches SYN++ with defaults, then compare;
   - soft-edge width (try 50 and 400 km/s; the gap should shrink as width falls);
   - grid resolution (`n_inner`, `n_outer` against SYN++ `p_size`, `bin_width`, `v_size`, `mu_size`). Check SYN++ itself is converged by rerunning it on finer grids.
5. **Record** the result as a new row in the "Validation log" in `docs/PLAN.md`: date, test, largest difference, notes (including fit biases). If synjax now departs from SYN++ on purpose, add or update a row in "Differences from SYN++" with what, why and the size of the effect.

## Adding a test

For a new ion or feature, copy the Si II config, change `ions`, the parameter lists and the reference line, load it with `load_ion` in a copy of `compare_synpp.py`, and add a row to the validation log. `synpp_port.py` handles one ion; if it needs new physics (several ions, a warping polynomial), port it from the ES source and check the port against SYN++ before using it to diagnose synjax.
