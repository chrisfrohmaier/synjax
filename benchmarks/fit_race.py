"""Time to a finished fit: SYNAPPS against synjax with L-BFGS (build order 6a).

Both codes fit the same SYN++ spectrum (a validation test from validation/synpp),
with the same five free parameters (log_tau, t_exc, v_min, v_e, v_phot), the same
bounds, the same errors (1% of the continuum) and the same starting points. Each
start is drawn at random near the true parameters. For each fit we record wall
time, model runs, final chi-squared and the error in each parameter.

    python benchmarks/fit_race.py si2_detached --starts 5
    python benchmarks/fit_race.py fe2_detached --starts 3 --workers 10

Use the detached tests: their shell starts above the photosphere, so v_min is a
real edge. In the attached tests v_min = v_phot and v_min trades off against
log_tau. SYNAPPS runs under MPI with --workers worker processes, one thread each
(rank 0 only steers the search). synjax runs on whatever device JAX finds.

SYNAPPS fits its own model's spectrum, so it can reach chi-squared 0. synjax
cannot: it differs from SYN++ by up to about 0.02, and the chi-squared of synjax at
the true parameters is printed as its floor. Results go to benchmarks/results.jsonl
and SYNAPPS's files to benchmarks/runs/ (ignored by git).
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from synjax import line_window, load_ion, make_bins, spectrum
from synjax.atomic import find_es_data

ROOT = Path(__file__).resolve().parent.parent
VALID = ROOT / "validation/synpp"
TESTS = {"si2_detached": (1401, "si2"), "fe2_detached": (2601, "fe2")}
TRUTH = dict(log_tau=0.5, t_exc=10000., v_min=13000., v_max=30000., v_e=2000.,
             v_phot=11000., t_phot=12000.)
FREE = ["log_tau", "t_exc", "v_min", "v_e", "v_phot"]
V_REF = 13000.  # log_tau is depth at 13,000 km/s, as v_ref in the SYNAPPS control file below
BOUNDS = dict(log_tau=(-2., 2.), t_exc=(5000., 25000.), v_min=(9000., 20000.),
              v_e=(500., 5000.), v_phot=(9000., 13000.))
SPREAD = dict(log_tau=0.3, t_exc=2000., v_min=500., v_e=500., v_phot=500.)
SCALE = np.array([1.0, 1e4, 1e4, 1e3, 1e4])  # puts every parameter near 1 for L-BFGS
SIGMA = 0.01  # error, as a fraction of the continuum
MPIRUN = os.environ.get("MPIRUN") or shutil.which("mpirun") or "/opt/homebrew/opt/open-mpi/bin/mpirun"
SYNAPPS = os.environ.get("SYNAPPS", str(Path.home() / "local/bin/synapps"))


def starts(n, seed):
    """n starting points, each parameter uniform within SPREAD of the truth."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p = {k: TRUTH[k] + rng.uniform(-SPREAD[k], SPREAD[k]) for k in FREE}
        p["v_min"] = max(p["v_min"], p["v_phot"] + 300.)  # keep the shell detached
        out.append(p)
    return out


SYNAPPS_YAML = """---
grid: {{bin_width: 0.3, v_size: 100, v_outer_max: 40.0}}
opacity: {{line_dir: {es}/lines, ref_file: {es}/refs.dat, form: exp, v_ref: 13.0, log_tau_min: -7.0}}
source: {{mu_size: 10}}
spectrum: {{p_size: 60, flatten: No}}
evaluator:
    target_file: target.dat
    vector_norm: 2
    regions: {{apply: [Yes], weight: [1], lower: [0], upper: [100000]}}
config:
    fit_file: target.fit
    cache_file: target.cache
    a0: {{fixed: Yes, start: 1, lower: 0, upper: 10, scale: 1}}
    a1: {{fixed: Yes, start: 0, lower: -10, upper: 10, scale: 1}}
    a2: {{fixed: Yes, start: 0, lower: -10, upper: 10, scale: 1}}
    v_phot: {{fixed: No, start: {v_phot}, lower: {v_phot_lo}, upper: {v_phot_hi}, scale: 1}}
    v_outer: {{fixed: Yes, start: 40, lower: 15, upper: 40, scale: 1}}
    t_phot: {{fixed: Yes, start: 12, lower: 5, upper: 25, scale: 1}}
    ions: [{ion}]
    active: [Yes]
    detach: [Yes]
    log_tau: {{fixed: [No], start: [{log_tau}], lower: [{log_tau_lo}], upper: [{log_tau_hi}], scale: [1]}}
    v_min: {{fixed: [No], start: [{v_min}], lower: [{v_min_lo}], upper: [{v_min_hi}], scale: [1]}}
    v_max: {{fixed: [Yes], start: [30], lower: [15], upper: [30], scale: [1]}}
    aux: {{fixed: [No], start: [{v_e}], lower: [{v_e_lo}], upper: [{v_e_hi}], scale: [1]}}
    temp: {{fixed: [No], start: [{t_exc}], lower: [{t_exc_lo}], upper: [{t_exc_hi}], scale: [1]}}
"""
# SYNAPPS's x vector: a0 a1 a2 v_phot v_outer t_phot, then per ion log_tau v_min v_max aux temp
X_INDEX = dict(v_phot=3, log_tau=6, v_min=7, v_e=9, t_exc=10)
KILO = {"log_tau": 1.0}  # every other parameter is in 1000 km/s or 1000 K in SYN++ files


def to_synpp(name, value):
    return value / KILO.get(name, 1000.)


def run_synapps(test, start, w, flux, cont, workdir, workers):
    workdir.mkdir(parents=True, exist_ok=True)
    np.savetxt(workdir / "target.dat", np.c_[w, flux, SIGMA * cont])
    fields = dict(es=find_es_data(), ion=TESTS[test][0])
    for k in FREE:
        fields[k] = to_synpp(k, start[k])
        fields[k + "_lo"], fields[k + "_hi"] = (to_synpp(k, b) for b in BOUNDS[k])
    (workdir / "synapps.yaml").write_text(SYNAPPS_YAML.format(**fields))
    (workdir / "target.cache").unlink(missing_ok=True)  # no reuse between runs
    t0 = time.perf_counter()
    log = subprocess.run([MPIRUN, "--oversubscribe", "-np", str(workers + 1), SYNAPPS, "synapps.yaml"],
                         cwd=workdir, env={**os.environ, "OMP_NUM_THREADS": "1"},
                         capture_output=True, text=True, check=True).stdout
    wall = time.perf_counter() - t0
    (workdir / "log.txt").write_text(log)
    # The log prints the best point to 3 figures; the cache holds every point in full.
    f, x = min(((float(m[1]), [float(v) for v in m[2].split()]) for m in re.finditer(
        r"f=\[\s*(\S+)\s*\]\s*x=\[([^\]]+)\]", (workdir / "target.cache").read_text())
        if m[1] != "DNE"), key=lambda fx: fx[0])
    best = {k: x[i] * KILO.get(k, 1000.) for k, i in X_INDEX.items()}
    runs = int(re.search(r"Number of Evaluations\s*:\s*(\d+)", log).group(1))
    return dict(wall_s=wall, runs=runs, chi2=f ** 2, best=best)


def make_synjax_fit(test, w, target, n_v=100, n_mu=10, step=5):
    """L-BFGS fit; n_v, n_mu set the source-function grid, step (A) thins the wavelengths."""
    ion = load_ion(TESTS[test][0], w.min(), w.max())
    bins = make_bins(ion, origin=line_window(w.min(), w.max())[0])
    keep = np.isclose(np.mod(w - w[0], step), 0) | np.isclose(np.mod(w - w[0], step), step)
    W, Y = jnp.asarray(w[keep]), jnp.asarray(target[keep])

    def unpack(x):
        p = dict(TRUTH)
        p.update({n: x[i] * SCALE[i] for i, n in enumerate(FREE)})
        return p

    def chi2(x):
        return jnp.sum(((spectrum(unpack(x), W, ion, bins=bins, n_v=n_v, n_mu=n_mu, v_ref=V_REF) - Y) / SIGMA) ** 2)

    value_and_grad = jax.jit(jax.value_and_grad(chi2))
    x_true = np.array([TRUTH[n] for n in FREE]) / SCALE
    t0 = time.perf_counter()
    floor = float(value_and_grad(jnp.asarray(x_true))[0])  # also compiles
    compile_s = time.perf_counter() - t0
    bounds = [(lo / s, hi / s) for (lo, hi), s in zip((BOUNDS[n] for n in FREE), SCALE)]

    def fit(start):
        x0 = np.array([start[n] for n in FREE]) / SCALE
        t0 = time.perf_counter()
        r = minimize(lambda x: tuple(np.asarray(a) for a in value_and_grad(jnp.asarray(x))),
                     x0, jac=True, method="L-BFGS-B", bounds=bounds)
        wall = time.perf_counter() - t0
        best = {n: float(r.x[i] * SCALE[i]) for i, n in enumerate(FREE)}
        return dict(wall_s=wall, runs=int(r.nfev), chi2=float(r.fun), best=best,
                    message=str(r.message))

    return fit, floor, compile_s


def report(code, i, r):
    err = "  ".join(f"{k} {r['best'][k] - TRUTH[k]:+.3g}" for k in FREE)
    print(f"  {code:7s} start {i}: {r['wall_s']:7.1f} s, {r['runs']:4d} runs, "
          f"chi2 {r['chi2']:10.1f}   errors: {err}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("test", choices=TESTS)
    ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=10, help="SYNAPPS worker processes")
    ap.add_argument("--skip", choices=["synapps", "synjax"], help="run only the other code")
    ap.add_argument("--n-v", type=int, default=100, help="synjax source-function speeds")
    ap.add_argument("--n-mu", type=int, default=10, help="synjax source-function directions (per half)")
    ap.add_argument("--step", type=float, default=5, help="synjax wavelength step (A), a multiple of 5")
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results.jsonl"))
    a = ap.parse_args()

    s = np.loadtxt(VALID / f"{a.test}.dat")
    c = np.loadtxt(VALID / f"{TESTS[a.test][1]}_cont.dat")
    w, flux, cont = s[:, 0], s[:, 1], c[:, 1]
    dev = jax.devices()[0]
    host = dict(date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                host=platform.node(), platform=dev.platform, device=dev.device_kind,
                jax=jax.__version__, test=a.test, task="fit", sigma=SIGMA, seed=a.seed,
                n_v=a.n_v, n_mu=a.n_mu, step=a.step)
    print(f"{a.test}: {a.starts} starts, seed {a.seed}; synjax on {dev.platform}, "
          f"SYNAPPS with {a.workers} workers")
    if a.skip != "synjax":
        fit, floor, compile_s = make_synjax_fit(a.test, w, flux / cont, a.n_v, a.n_mu, a.step)
        print(f"  synjax: compiled in {compile_s:.1f} s; chi2 at the true parameters {floor:.1f} (its floor)")
    with open(a.out, "a") as out:
        for i, start in enumerate(starts(a.starts, a.seed)):
            print(f" start {i}: " + "  ".join(f"{k} {start[k]:.4g}" for k in FREE))
            if a.skip != "synapps":
                r = run_synapps(a.test, start, w, flux, cont, ROOT / f"benchmarks/runs/{a.test}/start{i}", a.workers)
                report("SYNAPPS", i, r)
                out.write(json.dumps({**host, "code": "synapps", "workers": a.workers, "start": i,
                                      "x0": start, **r}) + "\n")
            if a.skip != "synjax":
                r = fit(start)
                report("synjax", i, r)
                out.write(json.dumps({**host, "code": "synjax", "start": i, "x0": start,
                                      "compile_s": compile_s, "chi2_floor": floor, **r}) + "\n")
            out.flush()
