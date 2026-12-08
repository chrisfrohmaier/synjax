"""What do the cheap settings cost in accuracy? Run alone: it times things.

For each setting (source-function grid n_v x n_mu, S = W B, number of wavelengths):
  - Fe II gradient time (median of 2) and how far the Fe II spectrum moves from
    the default setting (max |difference|),
  - Si II fit against the sharp-edged SYN++ target (si2_detached_fine): wall time,
    gradients, errors in v_min and v_phot.
Writes benchmarks/plots/cost_accuracy.json; plot with plot_studies.py.
"""
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from synjax import line_window, load_ion, make_bins, spectrum

ROOT = Path(__file__).resolve().parents[2]
VALID = ROOT / "validation/synpp"
OUT = ROOT / "benchmarks/plots/cost_accuracy.json"
V_REF = 13000.  # as the SYN++ files
TRUTH = dict(log_tau=0.5, t_exc=10000., v_min=13000., v_max=30000., v_e=2000., v_phot=11000., t_phot=12000.)
FREE = ["log_tau", "t_exc", "v_min", "v_e", "v_phot"]
SCALE = np.array([1.0, 1e4, 1e4, 1e3, 1e4])
START = dict(log_tau=0.65, t_exc=11000., v_min=12700., v_e=2300., v_phot=11300.)
# name: (source, n_v, n_mu, wavelength step in A)
SETTINGS = {"default (full 100x10, 5 A)": ("full", 100, 10, 5), "full 50x5": ("full", 50, 5, 5),
            "full 25x5": ("full", 25, 5, 5), "full 50x3": ("full", 50, 3, 5),
            "dilute (S = W B)": ("dilute", 100, 10, 5), "full 100x10, 10 A": ("full", 100, 10, 10),
            "full 100x10, 20 A": ("full", 100, 10, 20), "full 50x5, 20 A": ("full", 50, 5, 20)}


def ion_and_bins(code):
    ion = load_ion(code, 3500., 7500.)
    return ion, make_bins(ion, origin=line_window(3500., 7500.)[0])


def kwargs(s):
    return dict(source=s[0], n_v=s[1], n_mu=s[2])


fe, fe_bins = ion_and_bins(2601)
si, si_bins = ion_and_bins(1401)
lam_all = np.arange(3500., 7500.1, 5.)
fe_ref = np.asarray(spectrum(dict(TRUTH), jnp.asarray(lam_all), fe, bins=fe_bins, v_ref=V_REF))

fine = np.loadtxt(VALID / "si2_detached_fine.dat")
cont = np.loadtxt(VALID / "si2_cont.dat")
assert np.allclose(fine[:, 0], lam_all) and np.allclose(cont[:, 0], lam_all)
si_target = fine[:, 1] / cont[:, 1]

results = []
for name, s in SETTINGS.items():
    keep = (np.round((lam_all - 3500.) / s[3]) * s[3] == lam_all - 3500.)
    lam = jnp.asarray(lam_all[keep])
    row = dict(name=name, source=s[0], n_v=s[1], n_mu=s[2], step=s[3], n_lam=int(keep.sum()))

    fe_spec = np.asarray(spectrum(dict(TRUTH), lam, fe, bins=fe_bins, **kwargs(s), v_ref=V_REF))
    row["fe_shift"] = float(np.abs(fe_spec - fe_ref[keep]).max())
    g = jax.jit(jax.grad(lambda p: jnp.sum(spectrum(p, lam, fe, bins=fe_bins, **kwargs(s), v_ref=V_REF) ** 2)))
    jax.block_until_ready(g(dict(TRUTH)))
    times = []
    for _ in range(2):
        t0 = time.perf_counter()
        jax.block_until_ready(g(dict(TRUTH)))
        times.append(time.perf_counter() - t0)
    row["fe_grad_s"] = float(np.median(times))

    Y = jnp.asarray(si_target[keep])

    def unpack(x):
        p = dict(TRUTH)
        p.update({n: x[i] * SCALE[i] for i, n in enumerate(FREE)})
        return p

    vg = jax.jit(jax.value_and_grad(
        lambda x: jnp.sum(((spectrum(unpack(x), lam, si, bins=si_bins, **kwargs(s), v_ref=V_REF) - Y) / 0.01) ** 2)))
    x0 = np.array([START[n] for n in FREE]) / SCALE
    jax.block_until_ready(vg(jnp.asarray(x0)))  # compile
    t0 = time.perf_counter()
    r = minimize(lambda x: tuple(np.asarray(a) for a in vg(jnp.asarray(x))), x0, jac=True, method="L-BFGS-B")
    row["si_fit_s"] = time.perf_counter() - t0
    row["si_runs"] = int(r.nfev)
    best = unpack(r.x)
    row.update({f"si_{n}_err": float(best[n] - TRUTH[n]) for n in FREE})
    results.append(row)
    print(f"{name:28s} Fe II grad {row['fe_grad_s']:6.1f} s, Fe II moves {row['fe_shift']:.4f};  Si II fit "
          f"{row['si_fit_s']:5.0f} s ({row['si_runs']} grads), v_min {row['si_v_min_err']:+5.0f}, "
          f"v_phot {row['si_v_phot_err']:+5.0f} km/s", flush=True)
    OUT.write_text(json.dumps(results, indent=1))
