"""How far do fitted parameters move when synjax is fitted to SYN++'s spectrum?

Fits synjax (with SYN++'s atomic data, binned as in compare_synpp.py) to the
SYN++ spectrum with L-BFGS, starting at the true parameters, and prints each
parameter's shift. A good model match gives shifts well below the errors we
would quote.
    python fit_bias.py [test]        # si2 (default) or fe2
"""
import runpy
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from synjax import spectrum

HERE = Path(__file__).parent
sys.argv = sys.argv[:2]
g = runpy.run_path(str(HERE / "compare_synpp.py"))
w, syn, ion, bins, P0 = g["w"], g["syn"], g["ion"], g["bins"], g["params"]
W, Y = jnp.asarray(w), jnp.asarray(syn)

NAMES = ["log_tau", "t_exc", "v_min", "v_e", "v_phot"]
SCALE = np.array([1.0, 1e4, 1e4, 1e3, 1e4])  # put every parameter near 1 for the optimiser


def unpack(x):
    p = dict(P0)
    p.update({n: x[i] * SCALE[i] for i, n in enumerate(NAMES)})
    return p


value_and_grad = jax.jit(jax.value_and_grad(
    lambda x: jnp.sum((spectrum(unpack(x), W, ion, bins=bins) - Y) ** 2)))
x0 = np.array([P0[n] for n in NAMES]) / SCALE
fit = minimize(lambda x: tuple(np.asarray(a) for a in value_and_grad(jnp.asarray(x))),
               x0, jac=True, method="L-BFGS-B")
best = unpack(fit.x)
d = np.asarray(spectrum(best, W, ion, bins=bins)) - syn
print(f"best fit: max |difference| {np.abs(d).max():.4f}, rms {np.sqrt(np.mean(d**2)):.4f}")
for n in NAMES:
    print(f"{n:8s} true {P0[n]:10.3f}  fit {float(best[n]):10.3f}  shift {float(best[n]) - P0[n]:+9.3f}")
