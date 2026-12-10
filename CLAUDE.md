# CLAUDE.md

Guidance for Claude Code working in this repository. Read this first, then `docs/PLAN.md`.

## What this project is

synjax is a JAX rewrite of the SYN++ supernova spectrum model, so spectra can be fitted fast on GPUs with full posteriors (NUTS in NumPyro) instead of SYNAPPS's gradient-free best fit. The science goal is to fit thousands of Type Ia spectra from 4MOST/TiDES, with LSST light curves, and build a classification from measured properties. Background and reasoning: `docs/PLAN.md`, `docs/IDEAS.md`.

The user is an astrophysicist who supervises a PhD student, Ed Charleton, whose code SIREN (Julia, template fitting with a host-galaxy component) is related. Do not build host-template fitting that duplicates SIREN without the user's say-so. The agreed design has SIREN supply priors to synjax.

## Current state

- `src/synjax/` holds a working forward model for any number of ions, with exact gradients and SYN++'s warping polynomial (`flatten=False`). Tests pass.
- **Atomic data** come from SYN++'s own files via `synjax.atomic.load_ion(ion, lam_min, lam_max)`, which returns an `Ion` (padded, masked arrays), or `load_ions([...], ...)` for several ions merged into one `Ion` (each line tagged with its ion, `species`). The load-time cut `min_strength` is relative to each reference line: for an ion with large log_tau use `tau_min / 10**log_tau_max`. `SI2_PLACEHOLDER` is for tests and tutorial 1 only; never use it for science.
- **Use bins for any ion with many lines**: `spectrum(params, lam, ion, bins=make_bins(ion))`. Without bins, every wavelength steps through every line, which is fine for tests and small ions but far too slow for Fe-group ions (~10^5 lines) and slow to differentiate.
- **SYN++'s source function** (light from every direction, with line overlap; `synjax.source`) is the default, `source="full"`. It costs about ten times more than `source="dilute"` (S = W B); Fe II takes about 5 s per spectrum on a laptop CPU.
- **Soft edges are 50 km/s** (`synjax.EDGE_WIDTH`), chosen 2026-12-08 on a detached-shell test against a sharp SYN++: fitted v_min bias +65 km/s (Si II), -5 km/s (Fe II). Narrower than about 25 km/s and the gradient grows bumps from the beam spacing; a test guards this. Judge edges with the `*_detached_fine` tests: SYN++ at its default grid places v_min only to 293 km/s.
- **Matches SYN++ to 0.009 (Si II), 0.015 (Fe II) and 0.020 (twelve-ion Type Ia demo)** with SYN++'s line lists (2026-12-08; see the Validation log in `docs/PLAN.md`). SYN++ is installed at `~/local/bin/syn++`, data in `~/local/share/es/`. Rerun the comparison after any change to the model and record it in the log.
- Next steps, in order, are in `docs/PLAN.md` under "Build order".

## Commands

Run everything from the project venv in `.venv/` (git ignores it). Do not use the system or conda Python.

**On Maverick** (the user's Linux desktop with an RTX 4090; `hostname` prints `Maverick`), read `MAVERICK.md` before running anything: it holds the machine's set-up, two traps (JAX defaults to the GPU there; pin CPU runs to cores 0-15) and the runs to do.

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev,inference]"   # once
.venv/bin/pytest
~/local/bin/syn++ validation/synpp/si2_test.yaml > validation/synpp/si2.dat   # SYN++ is installed on this machine
.venv/bin/python validation/synpp/compare_synpp.py [si2|fe2]  # needs <test>.dat and <test>_cont.dat
.venv/bin/jupyter nbconvert --to notebook --execute notebooks/01_spectrum_from_scratch.ipynb --output /tmp/check.ipynb
```

## Code rules

- **Pure functions, fixed shapes.** Everything in the model must work under `jit`, `grad` and `vmap`. No Python control flow on traced values; use `jnp.where`, `lax.scan`, `lax.cond`. Pad atomic data to fixed shapes and mask.
- **Double precision.** `jax_enable_x64` is set in `synjax/__init__.py`. Keep it.
- **Units.** km/s, angstroms, kelvin, eV. Convert at the boundary when reading or writing SYN++ files (1000 km/s, 1000 K).
- **Smoothness.** Never add a hard cutoff or step into the model. Use sigmoid edges with an explicit width, as in `tau_profile`. Guard square roots and divisions so gradients stay finite (see `dilution`).
- **Lines** are passed as an `Ion` (a NamedTuple pytree: `lam0, log_gf, e_low, mask, ref`), sorted blue to red. Multiply anything per line by `mask` so padding adds nothing, and pad with finite, harmless values.
- **Parameters** are passed as a dict: per-ion `log_tau, t_exc, v_min, v_max, v_e` (scalars for one ion, arrays with one entry per ion otherwise, in the `Ion`'s order), shared `v_phot, t_phot`, and the warp `a0, a1, a2` (used with `flatten=False`). Fit log optical depth, not optical depth. `log_tau` is the depth at `v_ref`, one speed shared by every ion and set as a keyword (`synjax.V_REF`, 10,000 km/s), as SYN++'s `opacity: v_ref`; when comparing with a SYN++ file, pass its `v_ref`.
- **Tests.** Every new physics function gets a test. Every new parameter gets a gradient-versus-finite-difference check in `tests/test_gradients.py`.
- `T_phot` has only a small gradient in the normalised spectrum: it enters only through the different Doppler shifts of the photosphere's light and the lines' glow, as in SYN++. Do not "fix" this; in the unflattened spectrum (`flatten=False`) it is about 20,000 times larger.
- **Follow SYN++ unless told otherwise**, and log every deliberate change in "Differences from SYN++" in `docs/PLAN.md`. The user wants to improve on SYN++ where we can (an exact relativistic mode is planned), with each change stated plainly in the docs and any paper.

## Documentation rule (important)

The user wants this project to double as a teaching tool. **Whenever you add or change library code, add or update the matching tutorial notebook in `notebooks/`.** Use the `write-tutorial` skill in `.claude/skills/`. In short: physics in plain words first, then the equation in LaTeX, then the code in small blocks, each explained, with a runnable example and plot per section. Write for a beginner. The notebook teaches; the library holds the code; the notebook ends by checking the library matches.

Keep `README.md` (status table, layout) and `docs/PLAN.md` up to date when things change.

## Writing style

The user follows Orwell's rules for all prose, including docstrings, comments, notebooks and docs:

- No stock metaphors or worn phrases.
- Short words over long ones; plain English over jargon where an everyday word exists.
- Cut every word that can be cut.
- Active voice.
- Say exactly what you mean; prefer concrete to abstract.

## Skills

- `.claude/skills/write-tutorial/` : how to write and check a tutorial notebook.
- `.claude/skills/validate-against-synpp/` : how to compare synjax with SYN++ and record the result.
