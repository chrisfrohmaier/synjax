# synjax

A differentiable version of the SYN++ supernova spectrum model, written in JAX.

SYN++ and SYNAPPS (Thomas, Nugent & Meza 2011, PASP 123, 237; [rcthomas/es](https://github.com/rcthomas/es)) fit supernova spectra with a simple, parameterised model of the ejecta. SYNAPPS searches for one best fit with a pattern-search optimiser that uses no gradients. On a CPU server a fit can take hours, and it gives no error bars.

synjax rewrites the forward model in JAX. That gives two things SYNAPPS cannot:

- **Speed.** The model compiles and runs on a GPU, and batches thousands of spectra.
- **Error bars.** JAX gives exact gradients, so samplers such as NUTS (in NumPyro) can map the full posterior, including how parameters trade off in blended features.

The long-term aim is to fit the tens of thousands of thermonuclear supernova spectra from 4MOST/TiDES, with LSST light curves, and classify Type Ia subtypes by measured physical properties rather than by the first object of each kind. See `docs/PLAN.md` and `docs/IDEAS.md`.

## Status

Early prototype. One ion at a time, with SYN++'s own atomic data, lines summed into wavelength bins as in SYN++; no fitting yet. Checked against SYN++: Si II agrees to 0.016 in normalised flux (rms 0.004) and fits recover v_phot to within 100 km/s; Fe II agrees to 0.04, with fits biased by 100 to 200 km/s because synjax lacks SYN++'s fuller source function. Deliberate differences from SYN++ are listed in `docs/PLAN.md`. Next: that source function, then several ions at once.

| Works | Not yet |
| --- | --- |
| One ion at a time, any ion in SYN++'s line lists (Fe II: 0.6 s per spectrum on CPU) | SYN++'s fuller source function (needed for Fe-group ions) |
| `jit`, `vmap`, `lax.scan` throughout; ~20 ms per 800-point spectrum on CPU | Several ions at once |
| Exact gradients, checked against finite differences | Warping polynomial, host galaxy, dust |
| Tests and a tutorial notebook | NumPyro model and NUTS fits |

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,inference]"
.venv/bin/pytest                # 26 tests, about 15 s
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

Units: speeds in km/s, wavelengths in angstroms, temperatures in kelvin. SYN++ control files use 1000 km/s and 1000 K.

## Layout

```
src/synjax/          the library; one module per tutorial section
  constants.py       units and constants
  blackbody.py       Planck function, Doppler-shifted light
  geometry.py        Doppler factor, resonance points, dilution factor
  opacity.py         Sobolev optical depths, the Ion data type
  atomic.py          reading SYN++'s line lists and reference lines
  binning.py         summing lines into wavelength bins; windows
  transfer.py        beam grid, formal integral and flux
  inference.py       loss (fitting to come)
notebooks/           tutorials that teach how each part works
tests/               pytest checks: spectrum shape, gradients
validation/synpp/    SYN++ configs, comparison scripts, NumPy port of SYN++
docs/PLAN.md         design, build order, risks, validation log
docs/IDEAS.md        science goals and future projects
CLAUDE.md            instructions for Claude Code
.claude/skills/      Claude Code skills for this project
```

## Documentation

Every part of the library has a tutorial notebook that explains the physics in plain words, gives the equations in LaTeX, then walks through the code with examples. They are written for beginners and meant for teaching. Start with `notebooks/01_spectrum_from_scratch.ipynb`.

## Related work

SIREN ([EdCharleton/SIREN](https://github.com/EdCharleton/SIREN)), a template-based spectroscopic classifier in Julia by Ed Charleton (Southampton), fits supernova and host-galaxy templates together. The plan is for SIREN to run first on survey spectra and pass redshift, type, phase and host fraction to synjax as priors. Host-galaxy template work belongs to SIREN; coordinate with Ed before building anything that overlaps.
