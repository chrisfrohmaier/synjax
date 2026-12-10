"""Where does one gradient of the SN 2011fe fit spend its time?

The fit in race_2011fe.py costs one chi-squared and its gradient per model run. This
script times that, and each part of the model on its own, at the starting point:

  depths   binned_taus: sum every line's depth into its bin, one depth per ion
  source   source_function: light reaching each bin from every direction
  dilute   the whole chi-squared with source="dilute" (no source function), so
           dilute - depths is about the cost of the formal integral
  full     the whole chi-squared, as the fit runs it

each as a value (forward) and as value and gradient, on the cheap source grid
(50 x 5) and SYN++'s (100 x 10), and the full chi-squared again on half the
wavelengths. XLA's own estimates of the work (flops), memory traffic (bytes) and
scratch memory come from the compiled code.

    .venv/bin/python benchmarks/profile_gradient.py              # about 15 minutes
    .venv/bin/python benchmarks/profile_gradient.py --trace DIR  # also a trace for
        Perfetto (ui.perfetto.dev) of one cheap-grid gradient
"""
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from race_2011fe import BOX, FIXED, RUN, SPEC_KW, V_REF, V_OUTER, load_lines, load_target  # noqa: E402

from synjax import EDGE_WIDTH, spectrum_residuals  # noqa: E402
from synjax.binning import binned_taus  # noqa: E402
from synjax.source import source_function  # noqa: E402


def measure(name, f, u, repeats):
    """Compile f, then time it; return a row with seconds and XLA's estimates."""
    t0 = time.perf_counter()
    compiled = jax.jit(f).lower(u).compile()
    compile_s = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        jax.block_until_ready(compiled(u))
        times.append(time.perf_counter() - t0)
    cost = compiled.cost_analysis()
    cost = cost[0] if isinstance(cost, (list, tuple)) else (cost or {})
    mem = compiled.memory_analysis()
    row = dict(name=name, seconds=min(times), compile_s=compile_s,
               gflop=cost.get("flops", np.nan) / 1e9,
               gbytes=cost.get("bytes accessed", np.nan) / 1e9,
               scratch_gb=getattr(mem, "temp_size_in_bytes", np.nan) / 1e9)
    print(f"{name:34s} {row['seconds']:8.2f} s  (compile {compile_s:5.1f} s)  "
          f"{row['gflop']:9.1f} GFLOP  {row['gbytes']:9.1f} GB moved  "
          f"{row['scratch_gb']:6.2f} GB scratch", flush=True)
    return row


def main():
    lam, flux, err, start = load_target()
    ion, bins = load_lines(lam)
    print(f"{lam.size} wavelengths; {int(ion.mask.sum())} lines in {bins.lam.shape[0]} bins; "
          f"formal-integral window {bins.window} bins, source window {bins.source_window} bins; "
          f"{jax.device_count()} {jax.devices()[0].platform} device(s)\n", flush=True)
    u = jnp.asarray(np.clip(BOX.to_unit(start), 0, 1))
    params = lambda u: BOX.to_params(u, FIXED)
    vg = lambda f: jax.value_and_grad(f)
    rows = []

    def depths(u):
        return jnp.sum(binned_taus(params(u), ion, bins, EDGE_WIDTH, V_REF)[1])

    def source(n_v, n_mu):
        def f(u):
            p = params(u)
            lam0, tau0 = binned_taus(p, ion, bins, EDGE_WIDTH, V_REF)
            return jnp.sum(source_function(p, lam0, tau0, bins.source_window, V_OUTER, n_v, n_mu,
                                           EDGE_WIDTH, V_REF))
        return f

    def chi2(n_v, n_mu, source="full", every=1):
        kw = {k: v for k, v in SPEC_KW.items() if k != "flatten"}
        r = spectrum_residuals(lam[::every], flux[::every], err[::every], ion, bins=bins,
                               n_v=n_v, n_mu=n_mu, source=source, **kw)
        return lambda u: jnp.sum(r(params(u)) ** 2)

    rows.append(measure("depths: value", depths, u, 3))
    rows.append(measure("depths: value + gradient", vg(depths), u, 3))
    rows.append(measure("dilute chi2: value", chi2(50, 5, "dilute"), u, 2))
    rows.append(measure("dilute chi2: value + gradient", vg(chi2(50, 5, "dilute")), u, 2))
    for n_v, n_mu, reps in ((50, 5, 2), (100, 10, 1)):
        g = f"{n_v}x{n_mu}"
        rows.append(measure(f"source {g}: value", source(n_v, n_mu), u, reps))
        rows.append(measure(f"source {g}: value + gradient", vg(source(n_v, n_mu)), u, reps))
        rows.append(measure(f"full chi2 {g}: value", chi2(n_v, n_mu), u, reps))
        rows.append(measure(f"full chi2 {g}: value + gradient", vg(chi2(n_v, n_mu)), u, reps))
    rows.append(measure("full chi2 50x5, half the points: v + g", vg(chi2(50, 5, every=2)), u, 2))

    if "--trace" in sys.argv:
        out = sys.argv[sys.argv.index("--trace") + 1]
        f = jax.jit(vg(chi2(50, 5)))
        jax.block_until_ready(f(u))
        with jax.profiler.trace(out):
            jax.block_until_ready(f(u))
        print(f"trace written to {out}")

    (RUN / "profile_gradient.json").write_text(json.dumps(rows, indent=1))
    print(f"\nsaved {RUN / 'profile_gradient.json'}")


if __name__ == "__main__":
    main()
