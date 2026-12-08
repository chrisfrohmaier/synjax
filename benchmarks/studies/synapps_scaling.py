"""How does SYNAPPS's run count grow with the number of free parameters?

Makes SYN++ spectra with 1 to 5 light ions (detached shells, 4 free parameters per
ion plus v_phot: 5 to 21 in all), then fits each with SYNAPPS from random starts near
the truth. Records model runs, wall time, chi-squared (0 at the truth) and the
largest velocity error. Writes benchmarks/plots/synapps_scaling.json; plot with
plot_studies.py.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ES = Path.home() / "local/share/es"
SYNPP = str(Path.home() / "local/bin/syn++")
SYNAPPS = str(Path.home() / "local/bin/synapps")
MPIRUN = shutil.which("mpirun") or "/opt/homebrew/opt/open-mpi/bin/mpirun"
WORK = ROOT / "benchmarks/runs/scaling"
OUT = ROOT / "benchmarks/plots/synapps_scaling.json"
# ion: (log_tau, v_min [1000 km/s], aux = v_e [1000 km/s], temp [1000 K])
IONS = {1401: (0.5, 13.0, 2.0, 10.0), 2001: (1.0, 12.5, 2.5, 8.0), 1601: (0.0, 12.0, 1.5, 12.0),
        800: (-0.3, 13.5, 3.0, 9.0), 1201: (0.2, 12.8, 2.0, 11.0)}
V_PHOT = 11.0
SPREAD = (0.3, 0.5, 0.5, 2.0)
BOUNDS = ((-2, 2), (9, 20), (0.5, 5), (5, 25))
HEAD = f"""grid: {{bin_width: 0.3, v_size: 100, v_outer_max: 40.0}}
opacity: {{line_dir: {ES}/lines, ref_file: {ES}/refs.dat, form: exp, v_ref: 13.0, log_tau_min: -7.0}}
source: {{mu_size: 10}}
spectrum: {{p_size: 60, flatten: No}}
"""


def lst(xs):
    return "[" + ", ".join(str(x) for x in xs) + "]"


def make_target(ions, work):
    cols = list(zip(*[IONS[i] for i in ions]))
    yaml = ("output: {min_wl: 3500.0, max_wl: 7500.0, wl_step: 5.0}\n" + HEAD + "setups:\n"
            f"    -   {{a0: 1.0, a1: 0.0, a2: 0.0, v_phot: {V_PHOT}, v_outer: 40.0, t_phot: 12.0,\n"
            f"         ions: {lst(ions)}, active: {lst(['Yes'] * len(ions))}, log_tau: {lst(cols[0])},\n"
            f"         v_min: {lst(cols[1])}, v_max: {lst([30.0] * len(ions))}, aux: {lst(cols[2])}, temp: {lst(cols[3])}}}\n")
    (work / "target_syn.yaml").write_text(yaml)
    out = subprocess.run([SYNPP, "target_syn.yaml"], cwd=work, capture_output=True, text=True, check=True).stdout
    s = np.loadtxt(out.splitlines())
    c = np.loadtxt(ROOT / "validation/synpp/si2_cont.dat")  # the continuum does not depend on the ions
    np.savetxt(work / "target.dat", np.c_[s[:, 0], s[:, 1], 0.01 * c[:, 1]])


def fit(ions, start, work, workers=10):
    n = len(ions)

    def block(name, k):
        lo, hi = BOUNDS[k]
        return (f"    {name}: {{fixed: {lst(['No'] * n)}, start: {lst(start['ion'][:, k])}, "
                f"lower: {lst([lo] * n)}, upper: {lst([hi] * n)}, scale: {lst([1] * n)}}}\n")

    yaml = ("---\n" + HEAD + """evaluator:
    target_file: target.dat
    vector_norm: 2
    regions: {apply: [Yes], weight: [1], lower: [0], upper: [100000]}
config:
    fit_file: target.fit
    cache_file: target.cache
    a0: {fixed: Yes, start: 1, lower: 0, upper: 10, scale: 1}
    a1: {fixed: Yes, start: 0, lower: -10, upper: 10, scale: 1}
    a2: {fixed: Yes, start: 0, lower: -10, upper: 10, scale: 1}
""" + f"    v_phot: {{fixed: No, start: {start['v_phot']}, lower: 9, upper: 13, scale: 1}}\n"
            "    v_outer: {fixed: Yes, start: 40, lower: 15, upper: 40, scale: 1}\n"
            "    t_phot: {fixed: Yes, start: 12, lower: 5, upper: 25, scale: 1}\n"
            f"    ions: {lst(ions)}\n    active: {lst(['Yes'] * n)}\n    detach: {lst(['Yes'] * n)}\n"
            + block("log_tau", 0) + block("v_min", 1)
            + f"    v_max: {{fixed: {lst(['Yes'] * n)}, start: {lst([30] * n)}, lower: {lst([15] * n)}, upper: {lst([30] * n)}, scale: {lst([1] * n)}}}\n"
            + block("aux", 2) + block("temp", 3))
    (work / "synapps.yaml").write_text(yaml)
    (work / "target.cache").unlink(missing_ok=True)
    t0 = time.perf_counter()
    log = subprocess.run([MPIRUN, "--oversubscribe", "-np", str(workers + 1), SYNAPPS, "synapps.yaml"],
                         cwd=work, env={**os.environ, "OMP_NUM_THREADS": "1"},
                         capture_output=True, text=True, check=True).stdout
    wall = time.perf_counter() - t0
    f, x = min(((float(m[1]), [float(v) for v in m[2].split()]) for m in re.finditer(
        r"f=\[\s*(\S+)\s*\]\s*x=\[([^\]]+)\]", (work / "target.cache").read_text()) if m[1] != "DNE"),
        key=lambda fx: fx[0])
    runs = int(re.search(r"Number of Evaluations\s*:\s*(\d+)", log).group(1))
    # x: a0 a1 a2 v_phot v_outer t_phot, log_tau[n], v_min[n], v_max[n], aux[n], temp[n]
    truth = np.array([IONS[i] for i in ions])
    v_min = np.array(x[6 + n: 6 + 2 * n])
    return dict(n_ions=n, n_free=1 + 4 * n, runs=runs, wall_s=wall, chi2=f * f,
                v_phot_err=(x[3] - V_PHOT) * 1000, v_min_err=((v_min - truth[:, 1]) * 1000).tolist(),
                log_tau_err=(np.array(x[6:6 + n]) - truth[:, 0]).tolist())


if __name__ == "__main__":
    n_starts = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 1  # resume from this many ions
    rng = np.random.default_rng(7 + first - 1)
    results = json.loads(OUT.read_text()) if first > 1 and OUT.exists() else []
    results = [r for r in results if r["n_ions"] < first]
    for n in range(first, 6):
        ions = list(IONS)[:n]
        work = WORK / f"{n}ions"
        work.mkdir(parents=True, exist_ok=True)
        make_target(ions, work)
        truth = np.array([IONS[i] for i in ions])
        for s in range(n_starts):
            ion = truth + rng.uniform(-1, 1, truth.shape) * np.array(SPREAD)
            v_phot = V_PHOT + rng.uniform(-0.5, 0.5)
            ion[:, 1] = np.maximum(ion[:, 1], v_phot + 0.3)
            r = fit(ions, dict(ion=np.round(ion, 4), v_phot=round(v_phot, 4)), work)
            r["start"] = s
            results.append(r)
            print(f"{n} ions ({r['n_free']:2d} free): {r['runs']:6d} runs, {r['wall_s']:6.1f} s, chi2 {r['chi2']:9.1f}, "
                  f"v_phot err {r['v_phot_err']:+5.0f}, worst v_min err {max(map(abs, r['v_min_err'])):4.0f} km/s", flush=True)
            OUT.write_text(json.dumps(results, indent=1))
