# synjax

A differentiable version of the SYN++ supernova spectrum model, written in JAX.

SYN++ and SYNAPPS (Thomas, Nugent & Meza 2011, PASP 123, 237; [rcthomas/es](https://github.com/rcthomas/es)) fit supernova spectra with a simple, parameterised model of the ejecta. SYNAPPS searches for one best fit with a pattern-search optimiser that uses no gradients. On a CPU server a fit can take hours, and it gives no error bars.

synjax rewrites the forward model in JAX. That gives two things SYNAPPS cannot:

- **Speed.** The model compiles and runs on a GPU, and batches thousands of spectra.
- **Error bars.** JAX gives exact gradients, so samplers such as NUTS (in NumPyro) can map the full posterior, including how parameters trade off in blended features.

The long-term aim is to fit the tens of thousands of thermonuclear supernova spectra from 4MOST/TiDES, with LSST light curves, and classify Type Ia subtypes by measured physical properties rather than by the first object of each kind. See `docs/PLAN.md` and `docs/IDEAS.md`.

## Status

Prototype of the full forward model: any number of ions at once, with SYN++'s own atomic data, lines summed into wavelength bins (one depth per ion per bin), SYN++'s source function (light from every direction, with line overlap) and its warping polynomial; no fitting yet. Checked against SYN++: Si II agrees to 0.009 in normalised flux (rms 0.002), Fe II to 0.015 (rms 0.003), and the twelve-ion Type Ia demo shipped with SYN++ to 0.020 (rms 0.007). Soft 50 km/s velocity edges stand in for SYN++'s hard ones; against a sharp SYN++ they bias fitted v_min by +65 km/s (Si II) and -5 km/s (Fe II). Deliberate differences from SYN++ are listed in `docs/PLAN.md`. Next: a NumPyro model and a fit of SN 2011fe.

| Works | Not yet |
| --- | --- |
| Any number of ions at once, from SYN++'s line lists | GPU timings |
| SYN++'s source function with line overlap (Fe II: about 5 s per spectrum on a laptop CPU, twelve ions about 16 s) | Host galaxy, dust |
| SYN++'s unflattened output and warping polynomial (`flatten=False`) | NumPyro model and NUTS fits |
| `jit`, `vmap`, `lax.scan` throughout; exact gradients, checked against finite differences | |
| Tests and five tutorial notebooks | |

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,inference]"
.venv/bin/pytest                # 60 tests, about a minute
```

For GPU, install the CUDA build of JAX first (see the JAX install guide).

## Quick start

```python
import jax.numpy as jnp
import synjax

params = dict(log_tau=0.5, t_exc=10000., v_min=11000., v_max=30000.,
              v_e=2000., v_phot=11000., t_phot=12000.)
lam = jnp.linspace(3500, 7500, 800)
si2 = synjax.load_ion(1401, 3500.0, 7500.0)       # Si II from SYN++'s line list
flux = synjax.spectrum(params, lam, si2)          # normalised to the continuum
```

Several ions: merge them into one line list and give each per-ion parameter one entry per ion, in the same order. `log_tau` is each reference line's optical depth at `v_ref` (10,000 km/s by default, shared by all ions, as in SYN++). With `flatten=False` the result is SYN++'s unflattened flux times its warping polynomial (`a0`, `a1`, `a2`), which is what to fit to real data.

```python
ions = synjax.load_ions([1401, 2001], 3500.0, 7500.0)  # Si II, Ca II
params = dict(log_tau=jnp.array([0.5, 1.0]), t_exc=jnp.array([10000., 8000.]),
              v_min=jnp.array([11000., 11000.]), v_max=jnp.array([30000., 30000.]),
              v_e=jnp.array([2000., 1500.]), v_phot=11000., t_phot=12000.,
              a0=1.0, a1=-0.5, a2=0.3)
flux = synjax.spectrum(params, lam, ions, bins=synjax.make_bins(ions), flatten=False)
```

Units: speeds in km/s, wavelengths in angstroms, temperatures in kelvin. SYN++ control files use 1000 km/s and 1000 K.

## Layout

```
src/synjax/          the library; one module per tutorial section
  constants.py       units and constants
  blackbody.py       Planck function, Doppler-shifted light
  geometry.py        Doppler factor, resonance points, dilution factor
  opacity.py         Sobolev optical depths, the Ion data type, merging ions
  atomic.py          reading SYN++'s line lists and reference lines
  binning.py         summing lines into wavelength bins; windows
  source.py          SYN++'s source function: light from every direction, line overlap
  transfer.py        beam grid, formal integral, flux, warping polynomial
  inference.py       loss (fitting to come)
notebooks/           tutorials that teach how each part works
tests/               pytest checks: spectrum shape, gradients
validation/synpp/    SYN++ configs, comparison scripts, NumPy port of SYN++
benchmarks/          timing on CPU and GPU (timing.py, results.jsonl)
docs/PLAN.md         design, build order, risks, validation log
docs/IDEAS.md        science goals and future projects
CLAUDE.md            instructions for Claude Code
.claude/skills/      Claude Code skills for this project
```

## Documentation

Every part of the library has a tutorial notebook that explains the physics in plain words, gives the equations in LaTeX, then walks through the code with examples. They are written for beginners and meant for teaching. Start with `notebooks/01_spectrum_from_scratch.ipynb`.

## Related work

SIREN ([EdCharleton/SIREN](https://github.com/EdCharleton/SIREN)), a template-based spectroscopic classifier in Julia by Ed Charleton (Southampton), fits supernova and host-galaxy templates together. The plan is for SIREN to run first on survey spectra and pass redshift, type, phase and host fraction to synjax as priors. Host-galaxy template work belongs to SIREN; coordinate with Ed before building anything that overlaps.
