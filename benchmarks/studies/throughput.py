"""Can synjax fill the laptop's cores? Gradients per minute, four ways. Run alone.

  single : one process, one gradient at a time (as in fit_race.py)
  vmap   : one process, a batch of gradients with vmap
  procs  : several processes at once, each one gradient at a time
  pmap   : one process, the CPU split into several JAX devices, one gradient each
Each worker compiles, waits for a shared start time, then times K gradients.
Writes benchmarks/plots/throughput.json; plot with plot_studies.py.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/plots/throughput.json"
PY = sys.executable


def worker(code, mode, n, k, t_start):
    if mode == "pmap":
        os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={n}"
    import jax
    import jax.numpy as jnp
    from synjax import line_window, load_ion, make_bins, spectrum
    lam = jnp.linspace(3500., 7500., 801)
    ion = load_ion(code, 3500., 7500.)
    bins = make_bins(ion, origin=line_window(3500., 7500.)[0])
    P = dict(log_tau=0.5, t_exc=1e4, v_min=13000., v_max=3e4, v_e=2000., v_phot=11000., t_phot=12000.)
    g = jax.grad(lambda p: jnp.sum(spectrum(p, lam, ion, bins=bins) ** 2))
    if mode in ("vmap", "pmap"):
        batch = {key: jnp.full(n, val) + jnp.linspace(0, 1, n) for key, val in P.items()}
        f = jax.jit(jax.vmap(g)) if mode == "vmap" else jax.pmap(g)
        arg, per_call = batch, n
    else:
        f, arg, per_call = jax.jit(g), P, 1
    jax.block_until_ready(f(arg))
    time.sleep(max(0.0, t_start - time.time()))
    t0 = time.time()
    for _ in range(k):
        jax.block_until_ready(f(arg))
    print(json.dumps(dict(grads=k * per_call, t0=t0, t1=time.time())))


def run(code, mode, n, k, margin):
    t_start = time.time() + margin
    procs = n if mode == "procs" else 1
    ps = [subprocess.Popen([PY, __file__, "worker", str(code), mode, str(n if mode != "procs" else 1),
                            str(k), str(t_start)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
          for _ in range(procs)]
    rows = [json.loads(p.communicate()[0].strip().splitlines()[-1]) for p in ps]
    late = max(r["t0"] for r in rows) - t_start
    wall = max(r["t1"] for r in rows) - min(r["t0"] for r in rows)
    grads = sum(r["grads"] for r in rows)
    return dict(ion=code, mode=mode, n=n, grads=grads, wall_s=wall, per_min=60 * grads / wall,
                late_start_s=late)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]))
        sys.exit()
    plan = [(1401, "single", 1, 6, 25), (1401, "vmap", 4, 3, 30), (1401, "procs", 4, 6, 35),
            (1401, "pmap", 4, 3, 30),
            (2601, "single", 1, 3, 60), (2601, "vmap", 2, 2, 75), (2601, "procs", 2, 3, 80),
            (2601, "pmap", 2, 2, 75)]
    results = []
    for code, mode, n, k, margin in plan:
        r = run(code, mode, n, k, margin)
        results.append(r)
        print(f"{'Si II' if code == 1401 else 'Fe II'} {mode:6s} x{n}: {r['per_min']:6.1f} gradients/min "
              f"({r['grads']} in {r['wall_s']:.0f} s; a worker started {r['late_start_s']:.0f} s late)", flush=True)
        OUT.write_text(json.dumps(results, indent=1))
