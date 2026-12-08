"""Error bars SYNAPPS cannot give: the Fisher matrix from synjax's exact derivatives.

For Gaussian noise sigma, the Fisher matrix is F = J^T J / sigma^2, where J is the
Jacobian of the spectrum with respect to the parameters (forward mode: one pass
per parameter). Its inverse approximates the covariance of the fitted parameters:
the error bars and correlations a posterior would show near the best fit.
Done for Si II and Fe II, detached (v_min = 13,000 km/s) and attached (v_min = v_phot),
at sigma = 1% of the continuum. Writes benchmarks/plots/fisher.json.
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from synjax import line_window, load_ion, make_bins, spectrum

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/plots/fisher.json"
FREE = ["log_tau", "t_exc", "v_min", "v_e", "v_phot"]
SIGMA = 0.01
lam = jnp.linspace(3500., 7500., 801)
results = []
for code, name in [(1401, "Si II"), (2601, "Fe II")]:
    ion = load_ion(code, 3500., 7500.)
    bins = make_bins(ion, origin=line_window(3500., 7500.)[0])
    for shell, v_min in [("detached", 13000.), ("attached", 11000.)]:
        P = dict(log_tau=0.5, t_exc=10000., v_min=v_min, v_max=30000., v_e=2000., v_phot=11000., t_phot=12000.)
        free = FREE if shell == "detached" else [f for f in FREE if f != "v_min"]

        def model(x):
            p = dict(P)
            p.update(dict(zip(free, x)))
            if shell == "attached":
                p["v_min"] = p["v_phot"]  # tied, as SYNAPPS's detach: No
            return spectrum(p, lam, ion, bins=bins, v_ref=v_min)  # depth at the true v_min, as when run

        x0 = jnp.array([P[f] for f in free])
        J = np.asarray(jax.jacfwd(model)(x0))
        F = J.T @ J / SIGMA ** 2
        cov = np.linalg.inv(F)
        err = np.sqrt(np.diag(cov))
        corr = cov / np.outer(err, err)
        results.append(dict(ion=name, shell=shell, free=free, err=err.tolist(), corr=corr.tolist(), sigma=SIGMA))
        print(f"{name} {shell}: " + ", ".join(f"{f} +-{e:.3g}" for f, e in zip(free, err)), flush=True)
        big = [(free[i], free[j], corr[i, j]) for i in range(len(free)) for j in range(i) if abs(corr[i, j]) > 0.8]
        if big:
            print("   strong correlations: " + ", ".join(f"{a}-{b} {c:+.2f}" for a, b, c in big), flush=True)
        OUT.write_text(json.dumps(results, indent=1))
