# Plan: rewriting SYN++ in JAX

## Goal

Replace SYNAPPS fitting with a differentiable SYN++ forward model in JAX. This fixes two problems:

- **Speed.** Fits take hours on CPUs. JAX compiles the model and runs it on a GPU, many spectra at once.
- **Error bars.** SYNAPPS uses APPSPACK, a pattern-search optimiser with no gradients, and returns one best fit. With JAX gradients we can sample the full posterior with NUTS in NumPyro.

The forward model itself must be in JAX. Wrapping the C++ code gives no gradients.

## Background

- SYN++ and SYNAPPS are part of ES (Elementary Supernova), by R. C. Thomas, P. E. Nugent and J. C. Meza (2011, PASP 123, 237). Source: github.com/rcthomas/es.
- SYN++ makes one synthetic spectrum. It assumes Sobolev optical depths, a sharp photosphere and pure resonance scattering, with OpenMP loops.
- SYNAPPS wraps SYN++ in APPSPACK, a parallel derivative-free optimiser.

## Size of the problem: SN 2011fe

Published SYNAPPS fits of SN 2011fe use about 10 to 12 ions, for example C I, C II, O I, Mg II, Si II, Si III, S II, Ca II, Fe II, Fe III, Co II and Ni II. U-band work adds Ti II, Cr II and Co III.

Each ion has five parameters (log optical depth, minimum and maximum velocity, e-folding length, excitation temperature). With global parameters (photosphere velocity and temperature, warping polynomial), twelve ions give roughly 60 to 70 parameters. NUTS handles that if gradients are clean.

Blends near 4300 and 4800 A mix three or more ions, so iron-group parameters will trade off. The posterior will show this; it is also where sampling will be hardest.

## Model structure

Each piece is a pure function JAX can compile. Tutorial 1 explains each in detail.

1. **Atomic data** (`atomic.py`, `opacity.py`). `load_ion` reads SYN++'s Kurucz line list and `refs.dat` once before fitting, keeps lines in SYN++'s wavelength window whose strength relative to the reference line reaches `min_strength` (default 1e-4) somewhere in 5,000 to 25,000 K, and returns an `Ion`: wavelengths, log gf and lower-level energies, sorted, padded and masked.
2. **Optical depths** (`opacity.py`). One reference line per ion with a free log optical depth; other lines scaled by gf, wavelength and a Boltzmann factor at the excitation temperature. Exponential fall-off with speed. Hard velocity cutoffs replaced by sigmoid edges of set width; check results do not depend on the width.
3. **Source function** (`source.py`; tutorial 4). Pure resonance scattering, S = mean intensity, as SYN++: on a grid of 100 speeds from v_phot to v_outer, each point averages 2 x 10 rays, from the photosphere (Doppler-shifted blackbody) or the outer edge (dark), dimmed and added to by every bluer bin they pass. Bins solved blue to red with `lax.scan`, carrying the last `source_window` bins' S; `jax.checkpoint` keeps gradient memory down. Read off the grid by linear interpolation in the formal integral, then carried into our frame by (lam0/lam_obs)^5 (I_lam lam^5 is invariant). `source="dilute"` keeps the cheaper S = W B(lam0).
4. **Formal integral** (`transfer.py`). Beams at midpoints of steps from 0 to v_phot and from v_phot to v_outer, as in SYN++. For each wavelength and beam, step through bins (or lines) blue to red: I = I exp(-tau) + S (1 - exp(-tau)). `lax.scan` over the bins within +-v_outer of the wavelength, `vmap` over wavelengths and beams. Reverse-mode gradients keep every step in memory; watch GPU memory.
5. **Output and fitting** (`inference.py`, to come). Warping polynomial; Gaussian likelihood with observed errors; NumPyro priors; NUTS started near a quick SYNAPPS best fit; check R-hat and effective sample size over several chains.

## Build order

1. ~~Port the forward model for one ion (Si II).~~ Done.
2. ~~**Check against SYN++** for the same settings (`validation/synpp/`).~~ Done. synjax now copies SYN++'s wavelength-to-speed mapping, beam grid and Doppler-shifted light, and matches SYN++ to 0.016 with the same line list (see Validation log).
2b. **Relativistic mode**, as a switch (`doppler="synpp" | "relativistic"`), agreed with the user on 2026-11-23. Exact Doppler mapping, intensity transform, aberration in the source function; settle light travel time from the literature (Jeffery's relativistic Sobolev work; TARDIS full-relativity mode). The user checks the derivation before it is built. Test that it tends to SYN++ mode as v/c -> 0. Then make it the default for science, keep SYN++ mode for comparison with SYNAPPS, and measure the velocity offset between modes.
2c. ~~**SYN++'s full source function**~~ Done 2026-11-27 (`synjax.source`, tutorial 4): angle integral with Doppler-shifted photosphere and line overlap, now the default (`source="full"`). Si II 0.0155 -> 0.0131, Fe II 0.041 -> 0.022 against SYN++; what is left is mostly the soft velocity edges (see build order 5). Costs about ten times more on CPU (Fe II: 5 s per spectrum, 20 s per gradient on a laptop); `source="dilute"` keeps S = W B.
3. ~~Load real atomic data, matching the SYN++ line list and `refs.dat` reference lines.~~ Done 2026-11-23 (`synjax.atomic`, tutorial 2). Light ions only for now: lines kept at the default cut for 3500 to 7500 A are Si II 286, S II 369, Ca II 132, but Fe II 121,816, Fe III 42,533, Co II 157,280.
4. ~~**Line binning**~~ Done 2026-11-23 (`synjax.binning`, tutorial 3): lines summed into 300 km/s log-wavelength bins on every run with `segment_sum`, each bin at the strength-weighted mean wavelength of its lines (or its centre, as SYN++); each wavelength scans only the bins within +-v_outer, a window sized at load time. Fe II (121,816 lines, 1224 bins, window 271): 0.6 s per spectrum on a laptop CPU. Si II gradient: 17 s line by line, 0.6 s binned.
4b. **Several ions** sharing one set of bins: one strength per ion per bin, so each ion keeps its own velocity profile exactly; then the warping polynomial. Check again against SYN++ for an SN 2011fe parameter set from the literature.
5. ~~Gradient checks for every parameter~~ (done 2026-11-23). ~~**Soft-edge width**~~ Done 2026-12-08: 50 km/s, the default (`synjax.EDGE_WIDTH`), for v_min, v_max, the photosphere and the start of each source-function ray. Tested 2026-11-27 on a detached shell (v_min = 13,000 > v_phot = 11,000 km/s) against SYN++ on a 10 km/s radial grid, so its cut is sharp (`*_detached_fine` tests; `fit_bias.py TEST WIDTH`, `edge_smoothness.py`). Fitted v_min bias with the centred sigmoid: Si II +199 / +65 / +43 / +32 km/s at 200 / 50 / 25 / 10 km/s; Fe II +208 / -5 / -40 km/s at 200 / 50 / 25. One-sided edges (exact depth inside the shell, half-Gaussian tail outside) do worse: Si II +327 / +167 / +90 km/s at 200 / 100 / 50, as the tail adds depth outside the shell and the fit pushes v_min out; dropped. Gradient in v_min wiggles by 0.0 / 0.1 / 1.2 / 7.8% at 200 / 50 / 25 / 10 km/s (beam spacing shows through below about 25); `test_v_min_gradient_smooth_at_default_edge_width` guards this. The attached tests (v_min = v_phot) cannot judge edges: v_min trades off against log_tau there and is weakly pinned. Open: about +30 km/s of Si II's v_min bias does not shrink with width.
6. **Timing.** The fair test is time to a finished fit, not time per spectrum: SYNAPPS fits, SYN++ only makes spectra. Two comparisons. (a) Best fit against best fit: SYNAPPS against synjax with L-BFGS, same data, same free parameters, same start; report wall time, CPU or GPU time, model runs, and how good the fit is. (b) Error bars: synjax with NUTS has no SYNAPPS counterpart; the fair baseline is a gradient-free sampler (such as emcee) on SYN++, which needs millions of runs at 60 to 70 parameters. Report NUTS time on its own, as the price of error bars. Time per spectrum (`benchmarks/timing.py`) is only the cost of one model run, which the run count multiplies. Laptop CPU, per run: SYN++ 0.059 s (Si II), 0.88 s (Fe II), after a start-up of about 0.1 s (2026-12-08; the 0.57 s and 2.1 s logged on 2026-11-27 timed one cold run of `syn++`); synjax Si II 0.24 s (`dilute`), 1.1 s (`full`), gradient 1.7 s and 5.7 s. A gradient costs 4 to 5 spectra but gives every derivative at once; a pattern search learns one direction per run.
   **(a) on single ions, laptop CPU, 2026-12-08** (`benchmarks/fit_race.py`; detached-shell tests on SYN++'s default grid; five free parameters; starts drawn within 0.3 dex, 2000 K and 500 km/s of the truth; SYNAPPS with 10 single-thread MPI workers, its default step tolerance and unit scales):

   | | Si II, 5 starts | Fe II, 3 starts |
   | --- | --- | --- |
   | SYNAPPS wall time per fit | 8 to 17 s | 108 to 232 s |
   | SYNAPPS model runs | 228 to 560 | 185 to 400 |
   | SYNAPPS chi-squared (0 at the truth) | 9 to 177 | 35 to 300 |
   | SYNAPPS v_min, v_phot errors | -356 to +330, -126 to +303 km/s | -356 to +330, -126 to +366 km/s |
   | synjax wall time per fit (+ one-off compile) | 42 to 62 s (+5 s) | 714 to 853 s (+34 s) |
   | synjax gradients | 19 to 27 | 23 to 28 |
   | synjax v_min, v_phot errors | -64, -2 km/s, every start | -158, -54 km/s, every start |

   On the laptop SYNAPPS finishes 3 to 5 times sooner, but stops in a different place from each start, 100 to 350 km/s from the truth of its own model. It often never moves v_min: in 3 of 5 Si II fits and 2 of 3 Fe II fits the final v_min is the starting value. SYN++'s optical depth changes only when v_min crosses a 293 km/s grid cell, so the fit is flat in v_min within a cell and the pattern search's small steps find nothing better. synjax reaches the same answer from every start, with 10 to 20 times fewer model runs. Its errors here come from the target's grid, not from synjax: fitted from the truth, synjax gives the same v_min shift against the default-grid Fe II target (-158 km/s) but -5 km/s against the 10 km/s grid (validation log). The run count should matter more at 60 to 70 parameters: a pattern search's runs grow with the number of parameters, a gradient's cost does not (untested). Next: the same on a cluster GPU (see "Hardware"), and for a full Type Ia at build order 7.
7. NumPyro model; fit one SN 2011fe spectrum; compare the posterior with published SYNAPPS fits.
8. Time series: several epochs per object, with some parameters shared.
9. Host galaxy and dust, with priors from SIREN and LSST photometry (see `docs/IDEAS.md`).

Each step comes with its tutorial notebook (see `CLAUDE.md`).

## Risks

- Non-smooth parts (velocity cutoffs, switching ions on or off). Choosing which ions to include is a model-comparison question, not a parameter.
- Several peaks in the posterior from blended features.
- GPU memory and run time, mainly for gradients. On a laptop CPU, Fe II takes 5 s per spectrum and 20 to 25 s per gradient with SYN++'s source function (0.6 s and 5 to 7 s with `source="dilute"`). A gradient over 801 wavelengths peaks at 7 to 8 GB with either source; the formal integral holds most of it (`jax.checkpoint` keeps the source function's share small). The source function is a scan over 1224 bins, each step about 5 x 10^5 independent ray-bin pairs: GPU-friendly, but sequential across bins. GPU timing is build order 6. Fallbacks: coarser source grids (`n_v=50, n_mu=5`: four times cheaper, moves Fe II by 0.002), or `source="dilute"` for light ions.
- Small numerical differences from SYN++ that need tracking down.
- A smooth host-galaxy continuum may trade off against the warping polynomial; priors on both need care.

## Hardware

Decided 2026-11-27.

- **Laptop (Apple M4): CPU only, for writing and checking code.** JAX cannot use Apple GPUs in double precision. Apple's `jax-metal` plugin has no float64, and its last release (0.1.1, late 2024) needs jaxlib 0.4.x while we use JAX 0.12. We do not plan to use it.
- **Cluster GPUs (SCIAMA, IRIDIS) for timing and science fits.** synjax needs double precision, so use data-centre cards (V100, A100, H100), which run float64 at half their float32 speed. The code runs unchanged with `jax[cuda12]`.
- **Desktop RTX 4090: later, and not for float64 work.** Gaming cards run float64 at 1/64 of their float32 speed. It is worth trying only if we test a float32 forward model, which would be a deliberate change, checked against SYN++ and logged under "Differences from SYN++".
- **Batching.** GPUs gain most when many spectra (or NUTS chains) run at once with `vmap`, which suits TiDES. Gradient memory limits batch size: about 3 GB per Si II spectrum and 8 GB per Fe II spectrum (see Risks).
- **When.** Time single ions on a cluster GPU now, to learn whether the source function's scan over bins runs well on a GPU. Save the full comparison, synjax on GPU against SYNAPPS on CPU, for when a full Type Ia fit exists (build order 7).

## Known quirks

- `T_phot` has a small gradient in the normalised spectrum. The photosphere's light and the lines' glow reach us with different Doppler factors, so they sample the blackbody's slope differently. SYN++ behaves the same way. It grows once the warping polynomial is added and the data are not normalised.
- SYN++ reference lines come from `refs.dat` (Si II 6347.11, the same line as synjax), but its line files (`lines/line.kurucz.*.fits`) give vacuum wavelengths (6348.86) while `refs.dat` gives air. SYN++ scales every line from the `refs.dat` values, so its 6348.86 line has 1.014 times the reference depth.
- Before 2026-11-23 synjax differed from SYN++ in three ways that biased fitted speeds by several hundred km/s: the other first-order wavelength-to-speed mapping, a 200 km/s sigmoid at the photosphere's edge, and no Doppler shift of the light. All three now follow SYN++. See "Differences from SYN++".
- SYN++ control files need `setups:` as a list (`- a0: ...`), not a `setup:` block.
- SYN++ places v_min (and v_max) only to its radial grid spacing: it works out optical depth on the grid (v_size points from v_phot to v_outer, 293 km/s for v_size 100, v_outer 40,000) with a hard cut, then interpolates linearly. Any v_min inside one grid cell gives exactly the same spectrum, so SYNAPPS v_min values carry that quantisation unless a finer v_size was used. Compare edges against SYN++ on a fine grid (`*_detached_fine`).

## Differences from SYN++

Every deliberate change from SYN++, for the documentation and the methods section of any paper. Keep this list complete.

| What | SYN++ | synjax | Why | Effect (Si II test) |
| --- | --- | --- | --- | --- |
| Velocity edges of each ion (v_min, v_max) | hard cutoffs, applied on the 293 km/s radial grid and interpolated (so v_min is placed only to the grid spacing) | sigmoid edges, width 50 km/s (`EDGE_WIDTH`; 200 before 2026-12-08) | hard cutoffs give no gradient | detached shell vs sharp SYN++: fitted v_min +65 (Si II), -5 (Fe II) km/s; were +199, +208 at 200 km/s |
| Gas hidden behind the photosphere | hard cutoff in z | sigmoid edge in z, width 50 km/s | gradients | < 0.001 |
| Optical depth with speed | on a 0.3 kkm/s opacity grid, interpolated | exact at each resonance point | no grid needed | small |
| Lines kept | every line in the window; per run, bins below `log_tau_min` dropped | lines below `min_strength` (relative to the reference line, over 5 to 25 kK) dropped once at load | fixed array shapes | none measurable for Si II (cuts from 1e-6 to 1e-3 give the same 0.0155) |
| Line positions | lines summed into 0.3 kkm/s bins, each at its bin centre (up to 150 km/s from the true line) | lines summed into the same bins, each bin at the strength-weighted mean wavelength of its lines (`position="weighted"`, default); `position="centre"` copies SYN++ | removes up to 150 km/s of error in line positions, at no cost | 0.009 between the two for Si II and Fe II; both match SYN++ equally well (0.0157 against 0.0160 for Si II) |
| Source function | angle integral at each point, with Doppler-shifted photosphere and dimming by bluer lines | the same (default, `source="full"`); `source="dilute"` gives W B(lam0) | `dilute` for speed only | `full` matches the port's SYN++ physics apart from soft edges; `dilute` adds 0.008 (Si II), 0.02 (Fe II) |
| Where a ray starts, in the source function | hard cut: bins bluer than the ray's start are skipped | sigmoid in (ray length - d), width 50 km/s | gradients with v_phot | within the soft-edge gap |
| Bins reached by each ray, in the source function | every bin from the ray's start | the `source_window` bins before each bin, sized so that it covers 2 v_outer | fixed shapes | none: no ray is longer than 2 v_outer |
| Optical depth in the source function | on the 0.3 kkm/s grid, interpolated | exact at each meeting point, as in the formal integral | no grid needed | small |

Matches SYN++: reference lines from `refs.dat`, Boltzmann scaling of line strengths, wavelength-to-speed mapping z = c (lam0/lam_obs - 1), beam grid tied to v_phot, Doppler-shifted photosphere light, (lam0/lam_obs)^5 factor on line emission (SYN++'s ^3 in B_nu), continuum normalisation, the source function's radial grid (100 points), ray directions (2 x 10 midpoints split at mu_crit) and linear interpolation of S.

Planned improvement: exact relativistic Doppler shifts as an option (build order 2b).

## Validation log

Record each comparison with SYN++ here: date, ES version, settings, largest difference, notes.

| Date | Test | Max difference | Notes |
| --- | --- | --- | --- |
| 2026-11-23 | Si II, `si2_test.yaml`, synjax placeholder lines | 0.18 at 4880 A | SYN++ (ES, local build on MacBook) Si II 6355 minimum 0.475 at 6135 A; synjax 0.476 at 6130 A. Gaps come from the placeholder line list: Si II 5041/5056 missing (the 4880 A feature), 3856 about twice too strong, 5958/5979 about 1.6 times too strong. `comparison.png`. |
| 2026-11-23 | Same, synjax run on SYN++'s own Si II list (`compare_synpp_linelist.py`, 98 lines) | 0.064 at 6060 A, rms 0.014 | All features match in place and shape. Left over: synjax absorbs a little more on the blue side of each trough. Not grids: SYN++ moves < 0.01 on much finer grids (bin_width 0.05, v_size 400, mu_size 40, p_size 300); synjax is unchanged from 200 to 800 beams; sigmoid width 200 to 20 km/s cuts it only to 0.061. `comparison_linelist.png`. |
| 2026-11-23 | Cause of the 0.064 (`decompose_synpp.py`, using `synpp_port.py`, a NumPy port of SYN++ that matches it to 4e-5) | see notes | Adding SYN++'s features to synjax one at a time, max (rms) difference: synjax 0.064 (0.014); sharp photosphere limb 0.054 (0.011); + SYN++ wavelength-to-speed mapping 0.024 (0.006); + Doppler-shifted photosphere light and nu^3 factor on line emission 0.012 (0.002); + angle-integrated source function 0.008 (0.002); + line overlap 0. Fitting synjax to SYN++ biases v_phot by -714 km/s and v_min by -372 km/s. A scratch prototype with the first three fixes cuts this to +99 and -2 km/s. `decomposition.png`. |
| 2026-11-23 | After adopting SYN++'s mapping, beam grid and Doppler-shifted light (`compare_synpp_linelist.py`, `fit_bias.py`) | 0.016 at 3730 A, rms 0.004 | As predicted by the port (0.012 for the same physics; the rest is synjax's soft tau edges). Fit biases: v_phot +99 km/s, v_min -2, v_e -85, log_tau +0.056, t_exc +38 K. Placeholder-line run (`compare_synpp.py`): Si II minimum 0.480 at 6140 A against SYN++ 0.475 at 6135 A; max difference still 0.18 from the missing lines. |
| 2026-11-23 | Si II with synjax's own loader (`load_ion(1401, ...)`, `compare_synpp.py`; `fit_bias.py`) | 0.0155 at 3730 A, rms 0.0036 | Same as with the hand-built line list. Unchanged for min_strength 1e-3, 1e-4, 1e-6 (192, 286, 333 lines). Fit biases: v_phot +97 km/s, v_min -2, v_e -84, log_tau +0.055, t_exc +39 K. log_tau now needs no correction: the reference line comes from refs.dat, as in SYN++. |
| 2026-11-23 | Si II, binned (300 km/s, weighted positions; `compare_synpp.py si2`) | 0.0157 at 3730 A, rms 0.0036 | Binned vs line by line: 1.8e-4 (weighted), 8.6e-3 (centre). Centre placement does not match SYN++ better (0.0160). With sharp edges and fine grids, binned synjax matches the port in W B mode to 0.0017: the rest of the 0.016 is soft edges (about 0.005), SYN++'s own grid error (about 0.008, the port moves this much on finer grids) and the source function. Fit biases unchanged: v_phot +97 km/s, v_min -2. |
| 2026-11-27 | Si II and Fe II with SYN++'s source function (`source="full"`, now default; `compare_synpp.py`, `fit_bias.py`) | Si II 0.0131 at 3730 A (rms 0.0029); Fe II 0.0216 at 4425 A (rms 0.0082) | Was 0.0155 and 0.041 with S = W B. Prototype with SYN++'s bin centres: new synjax vs the port's full physics 0.021 for Fe II, the same as old synjax vs the port's W B mode (0.020), so the source function matches and what is left is the soft edges. Library vs a plain-loop version (tutorial 4): 6e-16. Grids: (n_v, n_mu) = (50, 5) moves Fe II by 0.002, (200, 20) by 0.0005. Fit biases, Si II: v_phot -6 km/s (was +97), v_min -93 (was -2), v_e -40, t_exc +49 K, log_tau +0.034. Fe II: v_phot +31 (was -139), v_min -317 (was -201), v_e -33 (was +206), t_exc -6 K (was -136), log_tau +0.085. The v_min bias is the 200 km/s soft edge: Si II with 50 km/s edges gives max difference 0.0086 and biases v_phot +3, v_min +2, v_e -30, t_exc +15 K, log_tau +0.007; with 20 km/s, v_min +18, v_phot +2. Fe II with 50 km/s edges: max difference 0.0151 (rms 0.0034); biases v_phot -42, v_min -223, v_e +18, t_exc +12 K, log_tau +0.033. So for Fe II the edge explains under a third of the v_min bias. With v_min = v_phot, gas below v_min is hidden, and lowering v_min mostly rescales depth by exp(dv_min / v_e), which log_tau offsets: v_min is weakly pinned in this test and drifts with any small mismatch. |
| 2026-12-08 | All tests with 50 km/s edges, now the default (`compare_synpp.py`, `fit_bias.py`) | si2 0.0086 (rms 0.0016); fe2 0.0151 (0.0034); si2_detached 0.0153; fe2_detached 0.0245; si2_detached_fine 0.0167; fe2_detached_fine 0.0146 | With 200 km/s edges these were 0.0131, 0.0216, 0.0248, 0.0162, 0.048, 0.037. The default-grid detached runs carry SYN++'s 293 km/s v_min quantisation (0.026 to 0.028 on their own), so judge by the fine runs. Fit biases, si2: v_phot +3, v_min +2, v_e -30, t_exc +15 K, log_tau +0.007. fe2: v_phot -42, v_min -223, v_e +18, t_exc +12 K, log_tau +0.033 (v_min weakly pinned when v_min = v_phot). Detached, against sharp SYN++: Si II v_min +65, v_phot -2; Fe II v_min -5, v_phot -17. With S = W B (`source="dilute"`) the narrower edges make Fe II worse (0.055, was 0.041): the wide edges had partly hidden the missing line overlap. |
| 2026-11-27 | Detached shell, edge widths (`si2_detached`, `fe2_detached`, `*_detached_fine`; `fit_bias.py`, `edge_smoothness.py`) | 200 km/s edges vs sharp SYN++: Si II 0.048, Fe II 0.037; 50 km/s: 0.017, 0.015 | SYN++ at its default v_size 100 gives exactly the same spectrum for any v_min from 12,800 to 13,050 km/s (one 293 km/s grid cell) and jumps 12 to 14% outside it; the detached spectrum moves 0.026 to 0.028 between v_size 100 and 1000, and 0.010 (Si II) between 1000 and 3000, so the fine tests use 3000. Fit biases against v_size 3000, centred sigmoid: Si II 200 km/s: v_min +199, v_phot -79, v_e -81, t_exc +105 K; 100: v_min +110, v_phot -10; 50: v_min +65, v_phot -2, v_e -49, t_exc +25 K; 25: v_min +43; 10: v_min +32. Fe II 200: v_min +208, v_phot +36, v_e -100; 50: v_min -5, v_phot -17, v_e +7, t_exc +18 K, log_tau -0.006; 25: v_min -40, v_phot -36. One-sided edges, Si II: v_min +327 / +167 / +90 at 200 / 100 / 50. About +30 km/s of Si II's v_min bias does not shrink with width; cause not found. |
| 2026-11-23 | Fe II, binned (`fe2_test.yaml`, same parameters as Si II; `compare_synpp.py fe2`) | 0.041 at 5150 A, rms 0.011 | 121,816 lines, 1224 bins. Port matches SYN++ to 1e-4. Port with synjax's source function (W B) vs SYN++: 0.056; with angle integral but no line overlap: 0.067; so line overlap matters for Fe II. Binned synjax vs port W B with sharp edges and fine grids: 0.0022 (binning correct); with default 200 km/s edges: 0.020. Fit biases (`fit_bias.py fe2`): v_phot -139 km/s, v_min -201, v_e +206, t_exc -136 K, log_tau -0.028. |
| 2026-12-08 | Fe II detached, SYN++ default grid (`fit_bias.py fe2_detached 50`) | 0.0245 at 4815 A, rms 0.0064 | Fit biases from the truth: v_min -158 km/s, v_phot -54, v_e +41, t_exc +16 K, log_tau +0.010. Against the 10 km/s grid the v_min shift is -5, so SYN++'s 293 km/s grid causes the -158: it smears the edge into a ramp between the grid points either side of 13,000 km/s, and the sharper synjax edge moves blueward to match. The fit race (build order 6) lands on the same point from every start. |
