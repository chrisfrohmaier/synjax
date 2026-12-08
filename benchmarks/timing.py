"""Time synjax spectra and gradients on whatever device JAX finds (build order 6).

Runs the same tests as validation/synpp (Si II and Fe II, 3500 to 7500 A in 5 A
steps, 801 wavelengths, SYN++'s atomic data, 300 km/s bins) and times, for each
ion and source function:
  - compiling (first call),
  - one spectrum and one gradient (of a sum of squares, as in a fit),
  - a batch of spectra and gradients with vmap, as when fitting many spectra
    or running many NUTS chains at once.
XLA's estimate of the memory each call needs is reported too. Batches that run out of memory are
reported and skipped. Every result is also appended, one JSON object per line,
to the file given by --out, so runs on different machines can be compared.

    python benchmarks/timing.py                       # all defaults
    python benchmarks/timing.py --ions fe2 --source full --batch 1 8 32
    python benchmarks/timing.py --synpp               # also time SYN++ (CPU)

Needs SYN++'s line files: set SYNJAX_ES_DATA to the folder holding lines/ and
refs.dat (~/local/share/es on the laptop; copy it to the cluster).
"""
import argparse
import json
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from synjax import line_window, load_ion, make_bins, spectrum

ROOT = Path(__file__).resolve().parent.parent
IONS = {"si2": (1401, "Si II"), "fe2": (2601, "Fe II")}
PARAMS = dict(log_tau=0.5, t_exc=10000., v_min=11000., v_max=30000.,
              v_e=2000., v_phot=11000., t_phot=12000.)
LAM = jnp.linspace(3500.0, 7500.0, 801)


def timed(f, *args, repeats):
    """Seconds for the first call (compile + run) and median of later calls."""
    t0 = time.perf_counter()
    jax.block_until_ready(f(*args))
    first = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        times.append(time.perf_counter() - t0)
    return first, float(np.median(times))


def memory_gb(f, args):
    """XLA's estimate of the memory one call needs (arguments, outputs and
    scratch), in GB, or None if this backend gives none. Unlike the device's
    peak counter, it is not inflated by earlier tasks."""
    try:
        m = f.lower(args).compile().memory_analysis()
        return (m.argument_size_in_bytes + m.output_size_in_bytes + m.temp_size_in_bytes) / 1e9
    except Exception:  # noqa: BLE001
        return None


def batch_params(n, seed=0):
    """n parameter sets near PARAMS, each a (n,) array, so vmap has real work."""
    rng = np.random.default_rng(seed)
    p = {k: np.full(n, v) for k, v in PARAMS.items()}
    p["log_tau"] = p["log_tau"] + rng.uniform(-0.3, 0.3, n)
    p["v_phot"] = p["v_phot"] + rng.uniform(-500, 500, n)
    p["v_min"] = p["v_phot"]
    p["t_exc"] = p["t_exc"] + rng.uniform(-1000, 1000, n)
    return {k: jnp.asarray(v) for k, v in p.items()}


def bench(ion_key, source, batches, repeats, out):
    code, name = IONS[ion_key]
    ion = load_ion(code, float(LAM[0]), float(LAM[-1]))
    bins = make_bins(ion, origin=line_window(float(LAM[0]), float(LAM[-1]))[0])
    target = spectrum(PARAMS, LAM, ion, bins=bins, source=source)  # fake "data"

    def model(p):
        return spectrum(p, LAM, ion, bins=bins, source=source)

    def loss(p):
        return jnp.sum((model(p) - target) ** 2)

    tasks = {"spectrum": jax.jit(model), "gradient": jax.jit(jax.grad(loss)),
             "spectrum_batch": jax.jit(jax.vmap(model)),
             "gradient_batch": jax.jit(jax.vmap(jax.grad(loss)))}
    print(f"\n{name}: {ion.lam0.shape[0]} lines, {bins.lam.shape[0]} bins, source={source}")
    for task, f in tasks.items():
        sizes = batches if task.endswith("batch") else [1]
        for n in sizes:
            args = batch_params(n) if task.endswith("batch") else {k: jnp.asarray(v) for k, v in PARAMS.items()}
            row = dict(ion=ion_key, source=source, task=task, batch=n)
            try:
                first, each = timed(f, args, repeats=repeats)
                row.update(compile_s=first - each, run_s=each, per_spectrum_s=each / n,
                           memory_gb=memory_gb(f, args))
                mem = f", memory {row['memory_gb']:.2f} GB" if row["memory_gb"] else ""
                print(f"  {task:15s} n={n:<4d} compile {row['compile_s']:7.1f} s   "
                      f"run {each:8.3f} s   per spectrum {each / n:8.4f} s{mem}")
            except Exception as e:  # noqa: BLE001 (out of memory comes as several types)
                msg = str(e).splitlines()[0][:120]
                row.update(error=msg)
                print(f"  {task:15s} n={n:<4d} FAILED: {msg}")
            write(out, row)


def bench_synpp(out, extra=10):
    """Time SYN++ on the matching control files (wall clock, all CPU threads).

    A run of SYN++ spends most of its time starting up (reading the line list), which
    SYNAPPS pays once per fit, not once per spectrum. So time one setup, then 1 + extra
    copies of it in one file: the difference over extra is the cost per spectrum.
    """
    exe = shutil.which("syn++") or str(Path.home() / "local/bin/syn++")
    if not Path(exe).exists():
        print("\nSYN++ not found; skipping")
        return
    print("\nSYN++ (CPU):")
    for key, name in [("si2", "si2_test.yaml"), ("fe2", "fe2_test.yaml")]:
        text = (ROOT / "validation/synpp" / name).read_text()
        head, setup = text.split("setups:\n")
        times = []
        for copies in (1, 1 + extra):
            path = Path(out).with_name(f"_synpp_{key}.yaml")
            path.write_text(head + "setups:\n" + setup * copies)
            t0 = time.perf_counter()
            subprocess.run([exe, str(path)], check=True, stdout=subprocess.DEVNULL)
            times.append(time.perf_counter() - t0)
            path.unlink()
        each = (times[1] - times[0]) / extra
        print(f"  {key}: start-up and one spectrum {times[0]:.2f} s; each further spectrum {each:.3f} s")
        write(out, dict(ion=key, source="synpp", task="spectrum", batch=1, run_s=each,
                        per_spectrum_s=each, startup_s=times[0] - each))


def write(out, row):
    row = {**HOST, **row}
    with open(out, "a") as fh:
        fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ions", nargs="+", default=["si2", "fe2"], choices=IONS)
    ap.add_argument("--source", nargs="+", default=["dilute", "full"], choices=["dilute", "full"])
    ap.add_argument("--batch", nargs="+", type=int, default=[4, 16])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--synpp", action="store_true", help="also time SYN++ on this machine")
    ap.add_argument("--out", default=str(ROOT / "benchmarks/results.jsonl"))
    a = ap.parse_args()

    dev = jax.devices()[0]
    HOST = dict(date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                host=platform.node(), platform=dev.platform, device=dev.device_kind,
                jax=jax.__version__, x64=bool(jax.config.jax_enable_x64))
    print(f"JAX {HOST['jax']} on {HOST['host']}: {dev.platform} ({dev.device_kind}), "
          f"x64={HOST['x64']}, {len(jax.devices())} device(s)")
    for ion_key in a.ions:
        for source in a.source:
            bench(ion_key, source, a.batch, a.repeats, a.out)
    if a.synpp:
        bench_synpp(a.out)
