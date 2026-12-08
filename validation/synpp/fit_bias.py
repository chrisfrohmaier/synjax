"""How far do fitted parameters move when synjax is fitted to SYN++'s spectrum?

Fits synjax (with SYN++'s atomic data, binned as in compare_synpp.py) to the
SYN++ spectrum with L-BFGS, starting at the true parameters, and prints each
parameter's shift. A good model match gives shifts well below the errors we
would quote.
    python fit_bias.py [test] [width]
test: si2 (default), fe2, si2_detached, fe2_detached, or the *_detached_fine
runs (SYN++ on a 10 km/s grid, so its v_min cut is sharp). width: synjax's soft
edge in km/s (default: synjax.EDGE_WIDTH).
"""
import runpy
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from synjax import EDGE_WIDTH, spectrum

HERE = Path(__file__).parent
WIDTH = float(sys.argv[2]) if len(sys.argv) > 2 else EDGE_WIDTH
sys.argv = sys.argv[:2]
g = runpy.run_path(str(HERE / "compare_synpp.py"))
w, syn, ion, bins, P0, KW = g["w"], g["syn"], g["ion"], g["bins"], g["params"], g["kw"]
if ion.n_ions > 1:
    sys.exit("fit_bias.py fits one ion; the twelve-ion demo needs its own script")
W, Y = jnp.asarray(w), jnp.asarray(syn)

NAMES = ["log_tau", "t_exc", "v_min", "v_e", "v_phot"]
SCALE = np.array([1.0, 1e4, 1e4, 1e3, 1e4])  # put every parameter near 1 for the optimiser


def unpack(x):
    p = dict(P0)
    p.update({n: x[i] * SCALE[i] for i, n in enumerate(NAMES)})
    return p


value_and_grad = jax.jit(jax.value_and_grad(
    lambda x: jnp.sum((spectrum(unpack(x), W, ion, bins=bins, width=WIDTH, **KW) - Y) ** 2)))
x0 = np.array([P0[n] for n in NAMES]) / SCALE
fit = minimize(lambda x: tuple(np.asarray(a) for a in value_and_grad(jnp.asarray(x))),
               x0, jac=True, method="L-BFGS-B")
best = unpack(fit.x)
d0 = np.asarray(spectrum(P0, W, ion, bins=bins, width=WIDTH, **KW)) - syn
print(f"edge width {WIDTH:g} km/s: max |difference| {np.abs(d0).max():.4f}, rms {np.sqrt(np.mean(d0**2)):.4f}")
d = np.asarray(spectrum(best, W, ion, bins=bins, width=WIDTH, **KW)) - syn
print(f"best fit: max |difference| {np.abs(d).max():.4f}, rms {np.sqrt(np.mean(d**2)):.4f}")
for n in NAMES:
    print(f"{n:8s} true {P0[n]:10.3f}  fit {float(best[n]):10.3f}  shift {float(best[n]) - P0[n]:+9.3f}")
