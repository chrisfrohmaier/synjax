"""SN 2011fe near maximum: SYNAPPS against synjax on a real spectrum (build step 7).

The target is the Gemini-N/GMOS spectrum of 2011 September 13 (Parrent et al.
2012, ApJL 752, L26; +3.0 d from B maximum on their dates), in
data/sn2011fe/. Both codes fit the same rebinned file with the same twelve ions,
the same free parameters, bounds and start, and the same objective, chi-squared.

    python benchmarks/race_2011fe.py prepare      # target file and starting warp
    python benchmarks/race_2011fe.py synapps      # SYNAPPS, 10 MPI workers
    python benchmarks/race_2011fe.py synjax       # L-BFGS: cheap source grid, then SYN++'s
    python benchmarks/race_2011fe.py laplace      # error bars at the synjax best fit
    python benchmarks/race_2011fe.py plot

Choices, each needed because the paper gives ion lists but no fitted numbers:
- Ions and starting values: the twelve-ion Type Ia demo shipped with ES
  (validation/synpp/demo_warp.yaml). It holds every ion Parrent et al. name near
  maximum (Na I, C II, O I, Mg II, Si II, S II, Ca II, Fe II, Fe III), plus Si III,
  Co II and Ni II. One Si II component, not their two.
- Free: per ion log_tau, v_min and v_e (aux); v_phot, t_phot, a0, a1, a2. That is
  41 numbers. Fixed: T_exc (the demo's values; weakly constrained), v_max and
  v_outer (30,000 km/s).
- Wavelengths 3900-8900 A observed: outside this range the GMOS flux falls away
  from the SNfactory spectrophotometry of the same night (40% low at 3600 A,
  near zero beyond 9300 A). Chip gaps (straight-line fill) and the telluric O2
  A and B bands are masked. Rest frame with cz = 241 km/s. Mean flux in 10 A bins.
- Errors: the file has none. We use 2% of the flux, so chi-squared weighs every
  part of the spectrum by its fractional mismatch. Its absolute value is not a
  goodness of fit, only a common yardstick for the two codes.
"""
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from synjax import (Box, fit_lbfgs, laplace, line_window, load_ions, make_bins, spectrum,
                    spectrum_residuals, warp_terms)
from synjax.inference import WARP_TERMS
from synjax.atomic import find_es_data

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/sn2011fe/SN2011fe_2011-09-13_00-00-00_Gemini-N_GMOS_PTF.txt"
RUN = ROOT / "benchmarks/runs/sn2011fe"
TARGET = RUN / "target.dat"
CZ = 241.0  # km/s, Parrent et al. 2012
WINDOW = (3900.0, 8900.0)  # observed A
MASKS = [(3996, 4020), (4946, 4968), (6777, 6800), (8201, 8235),  # chip gaps
         (6860, 6950), (7580, 7700)]  # telluric O2 B and A bands
BIN = 10.0  # A
SIGMA = 0.02  # error as a fraction of the flux
V_REF, V_OUTER = 10000.0, 30000.0
MPIRUN = os.environ.get("MPIRUN") or shutil.which("mpirun") or "/opt/homebrew/opt/open-mpi/bin/mpirun"
SYNAPPS = os.environ.get("SYNAPPS", str(Path.home() / "local/bin/synapps"))

demo = yaml.safe_load(open(ROOT / "validation/synpp/demo_warp.yaml"))["setups"][0]
IONS = [int(i) for i in demo["ions"]]
K = len(IONS)
START = dict(log_tau=np.array(demo["log_tau"], float), v_min=1e3 * np.array(demo["v_min"], float),
             v_e=1e3 * np.array(demo["aux"], float), v_phot=1e3 * demo["v_phot"],
             t_phot=1e3 * demo["t_phot"])
FIXED = dict(t_exc=1e3 * np.array(demo["temp"], float), v_max=np.full(K, V_OUTER))
BOUNDS = dict(log_tau=(START["log_tau"] - 3.0, START["log_tau"] + 2.0),
              v_min=(np.full(K, 8000.0), np.full(K, 20000.0)),
              v_e=(np.full(K, 300.0), np.full(K, 12000.0)),
              v_phot=(8000.0, 15000.0), t_phot=(5000.0, 20000.0),
              a0=(0.2, 5.0), a1=(-10.0, 10.0), a2=(-10.0, 10.0))
BOX = Box(BOUNDS)
SPEC_KW = dict(v_ref=V_REF, v_outer=V_OUTER, flatten=False)


def prepare():
    """Rest-frame, masked, 10 A target; and the starting warp, fitted by least squares."""
    w, f = np.loadtxt(RAW).T
    good = (w > WINDOW[0]) & (w < WINDOW[1])
    for lo, hi in MASKS:
        good &= (w < lo) | (w > hi)
    rest = w / (1.0 + CZ / 299792.458)
    edges = np.arange(np.ceil(rest[good].min() / BIN) * BIN, rest[good].max(), BIN)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        inbin = (rest >= a) & (rest < b)
        if good[inbin].mean() > 0.5:  # most of the bin unmasked
            rows.append((0.5 * (a + b), f[inbin & good].mean()))
    lam, flux = np.array(rows).T
    flux = flux / np.median(flux)
    # Starting warp: the model with a0=1, a1=a2=0 times a quadratic, fitted to the data.
    ion, bins = load_lines(lam)
    base = np.asarray(spectrum({**START, **FIXED}, jnp.asarray(lam), ion, bins=bins, **SPEC_KW))
    x = lam / 6500.0 - 1.0
    wt = 1.0 / (SIGMA * flux)
    a, *_ = np.linalg.lstsq((base[:, None] * np.c_[np.ones_like(x), x, x**2]) * wt[:, None],
                            flux * wt, rcond=None)
    flux = flux / a[0]  # rescale the data so the starting a0 is 1
    RUN.mkdir(parents=True, exist_ok=True)
    np.savetxt(TARGET, np.c_[lam, flux, SIGMA * flux], fmt="%.6g",
               header=f"SN 2011fe GMOS 2011-09-13, rest frame (cz {CZ} km/s), {BIN:g} A bins; "
                      f"flux scaled; error {SIGMA:g} x flux")
    warp0 = dict(a0=1.0, a1=a[1] / a[0], a2=a[2] / a[0])
    (RUN / "start_warp.json").write_text(json.dumps(warp0))
    print(f"{lam.size} points, {lam.min():.0f}-{lam.max():.0f} A; starting warp {warp0}; "
          f"{ion.lam0.shape[0]} lines in {bins.lam.shape[0]} bins")


def load_lines(lam):
    """The twelve ions, cut so every line that can reach depth 1e-4 at v_ref (at the
    largest log_tau allowed) stays in."""
    cut = np.minimum(1e-4, 1e-4 / 10 ** BOUNDS["log_tau"][1])
    ion = load_ions(IONS, lam.min(), lam.max(), v_outer=V_OUTER, min_strength=cut)
    bins = make_bins(ion, v_outer=V_OUTER, origin=line_window(lam.min(), lam.max(), V_OUTER)[0])
    return ion, bins


def load_target():
    lam, flux, err = np.loadtxt(TARGET).T
    return lam, flux, err, {**START, **json.loads((RUN / "start_warp.json").read_text())}


def host_info(**extra):
    dev = jax.devices()[0]
    return dict(date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                host=platform.node(), platform=dev.platform, device=dev.device_kind,
                jax=jax.__version__, test="sn2011fe_gmos_20110913", task="fit", sigma=SIGMA,
                n_free=BOX.size, **extra)


def save_result(row):
    with open(ROOT / "benchmarks/results.jsonl", "a") as out:
        out.write(json.dumps(row, default=lambda a: np.asarray(a).tolist()) + "\n")


# ---------------------------------------------------------------- SYNAPPS

def synapps_yaml(start):
    k1 = lambda v: np.round(np.atleast_1d(v) / 1e3, 6).tolist()  # km/s or K to SYN++ units
    lt = lambda v: np.round(np.atleast_1d(v), 6).tolist()
    yes, no = [True] * K, [False] * K
    per_ion = lambda name, fixed, s, lo, hi: {name: dict(fixed=fixed, start=s, lower=lo, upper=hi, scale=[1] * K)}
    c = dict(
        grid=dict(bin_width=0.3, v_size=100, v_outer_max=V_OUTER / 1e3),
        opacity=dict(line_dir=f"{find_es_data()}/lines", ref_file=f"{find_es_data()}/refs.dat",
                     form="exp", v_ref=V_REF / 1e3, log_tau_min=-7.0),
        source=dict(mu_size=10), spectrum=dict(p_size=60, flatten=False),
        evaluator=dict(target_file="target.dat", vector_norm=2,
                       regions=dict(apply=[True], weight=[1], lower=[0], upper=[100000])),
        config=dict(
            fit_file="target.fit", cache_file="target.cache",
            # Scales as in ES's own SYNAPPS example; 1 for every per-ion parameter.
            a0=dict(fixed=False, start=start["a0"], lower=BOUNDS["a0"][0], upper=BOUNDS["a0"][1], scale=10),
            a1=dict(fixed=False, start=start["a1"], lower=BOUNDS["a1"][0], upper=BOUNDS["a1"][1], scale=20),
            a2=dict(fixed=False, start=start["a2"], lower=BOUNDS["a2"][0], upper=BOUNDS["a2"][1], scale=20),
            v_phot=dict(fixed=False, start=start["v_phot"] / 1e3, lower=BOUNDS["v_phot"][0] / 1e3,
                        upper=BOUNDS["v_phot"][1] / 1e3, scale=10),
            v_outer=dict(fixed=True, start=V_OUTER / 1e3, lower=15, upper=V_OUTER / 1e3, scale=1),
            t_phot=dict(fixed=False, start=start["t_phot"] / 1e3, lower=BOUNDS["t_phot"][0] / 1e3,
                        upper=BOUNDS["t_phot"][1] / 1e3, scale=20),
            ions=IONS, active=yes, detach=yes,  # detach: v_min is free, not tied to v_phot
            **per_ion("log_tau", no, lt(start["log_tau"]), lt(BOUNDS["log_tau"][0]), lt(BOUNDS["log_tau"][1])),
            **per_ion("v_min", no, k1(start["v_min"]), k1(BOUNDS["v_min"][0]), k1(BOUNDS["v_min"][1])),
            **per_ion("v_max", yes, k1(FIXED["v_max"]), [15] * K, k1(FIXED["v_max"])),
            **per_ion("aux", no, k1(start["v_e"]), k1(BOUNDS["v_e"][0]), k1(BOUNDS["v_e"][1])),
            **per_ion("temp", yes, k1(FIXED["t_exc"]), [5] * K, [25] * K)))
    class Plain(yaml.SafeDumper):  # write every list out, no &anchors
        def ignore_aliases(self, data):
            return True
    return yaml.dump(c, Dumper=Plain, default_flow_style=None, sort_keys=False, width=200)


def run_synapps():
    """SYNAPPS fit, run to its own stopping rule unless given a budget.
        --workers N   fitting processes (default 10); MPI adds one master
        --budget S    stop after S seconds and record the best point so far
    """
    workers = int(option("workers", "10"))
    budget = float(option("budget", "inf"))
    lam, flux, err, start = load_target()
    work = RUN / "synapps"
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(TARGET, work / "target.dat")
    (work / "synapps.yaml").write_text(synapps_yaml(start))
    (work / "target.cache").unlink(missing_ok=True)
    t0, c0 = time.perf_counter(), children_cpu()
    with open(work / "log.txt", "w") as log:
        proc = subprocess.Popen([MPIRUN, "--oversubscribe", "-np", str(workers + 1), SYNAPPS,
                                 "synapps.yaml"], cwd=work, env={**os.environ, "OMP_NUM_THREADS": "1"},
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=None if np.isinf(budget) else budget)
            stopped = False
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait()
            stopped = True
    wall, cpu = time.perf_counter() - t0, children_cpu() - c0
    if stopped:
        # Workers killed mid-run may not report their processor time; each ran flat out.
        cpu = max(cpu, workers * wall)
        record_synapps(wall, len(synapps_trace()), f"stopped at budget of {budget:.0f} s", cpu, workers)
        return
    if proc.returncode != 0:
        raise RuntimeError(f"SYNAPPS failed; see {work / 'log.txt'}")
    runs = int(re.search(r"Number of Evaluations\s*:\s*(\d+)", (work / "log.txt").read_text()).group(1))
    record_synapps(wall, runs, "converged", cpu, workers)


def children_cpu():
    """Processor seconds (user + system) of every finished child process."""
    import resource
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return u.ru_utime + u.ru_stime


def synapps_trace():
    """Objective f (chi2 = f^2) and parameters of every SYNAPPS run, in the order run."""
    text = (RUN / "synapps" / "target.cache").read_text()
    return [(float(m[1]), [float(v) for v in m[2].split()]) for m in re.finditer(
        r"f=\[\s*(\S+)\s*\]\s*x=\[([^\]]+)\]", text) if m[1] != "DNE"]


def record_synapps(wall, runs, status, cpu, workers=10):
    f, x = min(synapps_trace(), key=lambda fx: fx[0])
    # x: a0 a1 a2 v_phot v_outer t_phot, then log_tau, v_min, v_max, aux, temp for every ion
    per = lambda j: np.array(x[6 + j * K: 6 + (j + 1) * K])
    best = dict(a0=x[0], a1=x[1], a2=x[2], v_phot=1e3 * x[3], t_phot=1e3 * x[5],
                log_tau=per(0), v_min=1e3 * per(1), v_e=1e3 * per(3))
    r = dict(wall_s=wall, cpu_s=cpu, runs=runs, chi2=f ** 2, status=status, best=best)
    save_result({**host_info(code="synapps", workers=workers), **r})
    (RUN / "synapps_best.json").write_text(json.dumps(best, default=lambda a: np.asarray(a).tolist()))
    print(f"SYNAPPS ({status}): {wall:.0f} s, {cpu / 3600:.1f} CPU hours, {runs} runs, chi2 {f**2:.1f}")


def record_stopped_synapps():
    """Record a SYNAPPS run stopped by hand: wall time from the control file's
    creation to the time in synapps/stopped_at, runs counted from the cache."""
    work = RUN / "synapps"
    wall = float((work / "stopped_at").read_text()) - (work / "synapps.yaml").stat().st_mtime
    # Processor time was not measured; each of the 10 single-thread workers ran flat
    # out (seen in top), so take workers x wall time.
    record_synapps(wall, len(synapps_trace()), "stopped by hand, not converged", 10 * wall, 10)


# ---------------------------------------------------------------- synjax

def option(name, default=None):
    """--name VALUE from the command line."""
    flag = f"--{name}"
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def box_for(warp):
    """The free parameters: all 41, or 38 when the warp is solved, not searched."""
    if warp == "free":
        return BOX
    return Box({k: v for k, v in BOUNDS.items() if k not in WARP_TERMS})


def run_synjax():
    """synjax fit. Defaults copy SYNAPPS's set-up; options beyond it must be named:
        --warp solve    solve for a0, a1, a2 at every run (default: free, as SYNAPPS)
        --budget S      stop after S seconds in all, compilation included
        --tag NAME      name for this run's files and results row (default: the options)
        --max-runs A,B  most model runs on the cheap grid and on SYN++'s grid (default 600,200)
    Progress is saved after every model run to runs/sn2011fe/synjax_<tag>_progress.json.
    """
    warp = option("warp", "free")
    budget = float(option("budget", "inf"))
    tag = option("tag", f"{jax.devices()[0].platform}-warp-{warp}")
    lam, flux, err, start = load_target()
    ion, bins = load_lines(lam)
    box = box_for(warp)
    kw = {k: v for k, v in SPEC_KW.items() if k != "flatten"}
    caps = [int(n) for n in option("max-runs", "600,200").split(",")]
    stages = [("cheap grid", dict(n_v=50, n_mu=5), caps[0]), ("SYN++ grid", dict(n_v=100, n_mu=10), caps[1])]
    progress = RUN / f"synjax_{tag}_progress.json"
    dump = lambda obj: json.dumps(obj, default=lambda a: np.asarray(a).tolist())
    p, rows, t_start = start, [], time.perf_counter()
    for i, (name, grid, max_runs) in enumerate(stages):
        left = budget - (time.perf_counter() - t_start)
        if left <= 0:
            break
        # The cheap grid may use three quarters of what is left; the last stage the rest.
        limit = 0.75 * left if i < len(stages) - 1 else left
        resid = spectrum_residuals(lam, flux, err, ion, warp=warp, bins=bins, **grid, **kw)
        chi2 = lambda q, resid=resid: jnp.sum(resid(q) ** 2)
        save = lambda r, name=name: progress.write_text(dump(dict(stage=name, done=rows, now=r)))
        r = fit_lbfgs(chi2, box, FIXED, p, max_runs=max_runs,
                      max_seconds=None if np.isinf(limit) else limit, save=save,
                      log=lambda line, name=name: print(f"[{name}] {line}", flush=True))
        print(f"synjax {name}: compile {r['compile_s']:.0f} s, fit {r['wall_s']:.0f} s, "
              f"{r['runs']} runs, chi2 {r['chi2']:.1f} ({r['message']})", flush=True)
        rows.append(dict(stage=name, **grid, **{k: r[k] for k in ("chi2", "runs", "iterations",
                                                                  "wall_s", "cpu_s", "compile_s", "message", "trace")}))
        p = {**p, **{k: r["params"][k] for k in box.names}}
    best = {k: p[k] for k in box.names}
    if warp == "solve":
        best.update(warp_terms({**FIXED, **best}, lam, flux, err, ion, bins=bins, **kw))
    total = dict(wall_s=sum(s["wall_s"] for s in rows), cpu_s=sum(s["cpu_s"] for s in rows),
                 compile_s=sum(s["compile_s"] for s in rows),
                 runs=sum(s["runs"] for s in rows), chi2=rows[-1]["chi2"])
    options = dict(warp=warp, optimiser="lbfgs", budget_s=budget, free=box.size, max_runs=caps)
    save_result({**host_info(code="synjax"), "tag": tag, "options": options, **total,
                 "stages": rows, "best": best})
    (RUN / f"synjax_{tag}_best.json").write_text(dump(dict(options=options, best=best)))
    print(f"synjax total: {total['wall_s']:.0f} s fitting + {total['compile_s']:.0f} s compiling, "
          f"{total['cpu_s'] / 3600:.1f} CPU hours, "
          f"{total['runs']} runs, chi2 {total['chi2']:.1f}")


def run_laplace():
    """Laplace error bars at a synjax best fit.
        --tag NAME      the run (default: this device, warp searched)
        --fix A,B       free parameters to hold at the best fit, labelled as Box.labels
                        gives them, e.g. v_min[4]
        --auto-fix      also hold every parameter the data do not pin down: first a pass
                        with nothing held, then hold each parameter whose error is wider
                        than its bounds, and run again
    """
    tag = option("tag", f"{jax.devices()[0].platform}-warp-free")
    lam, flux, err, _ = load_target()
    ion, bins = load_lines(lam)
    saved = json.loads((RUN / f"synjax_{tag}_best.json").read_text())
    warp = saved["options"]["warp"]
    box = box_for(warp)
    best = {k: np.asarray(v) for k, v in saved["best"].items()}
    kw = {k: v for k, v in SPEC_KW.items() if k != "flatten"}
    resid = spectrum_residuals(lam, flux, err, ion, warp=warp, bins=bins, **kw)
    fix = [f for f in option("fix", "").split(",") if f]
    t0 = time.perf_counter()
    if "--auto-fix" in sys.argv:
        r = laplace(resid, box, FIXED, best, fix=fix)
        loose = ~r["fixed"] & ~(r["sigma"] < box.width)  # wider than the bounds, or nan
        fix += [lab for lab, f in zip(r["labels"], loose) if f]
        print("held (error wider than the bounds): " + ", ".join(fix))
    r = laplace(resid, box, FIXED, best, fix=fix)
    wall = time.perf_counter() - t0
    (RUN / f"laplace_{tag}.json").write_text(json.dumps(
        {k: (np.asarray(v).tolist() if k != "labels" else v) for k, v in r.items()}))
    print(f"Laplace: {wall:.0f} s for {box.size} columns")
    for lab, v, s, e in zip(r["labels"], r["value"], r["sigma"], r["at_edge"]):
        m = re.match(r"(\w+)\[(\d+)\]", lab)
        lab = f"{m[1]} {ION_NAMES[IONS[int(m[2])]]}" if m else lab
        print(f"  {lab:16s} {v:12.4g} +- {s:10.3g}" + ("   at a bound" if e else ""))
    print("held: " + (", ".join(lab for lab, f in zip(r["labels"], r["fixed"]) if f) or "none"))


# ---------------------------------------------------------------- plot

ION_NAMES = {601: "C II", 800: "O I", 1100: "Na I", 1201: "Mg II", 1401: "Si II", 1402: "Si III",
             1601: "S II", 2001: "Ca II", 2601: "Fe II", 2602: "Fe III", 2701: "Co II", 2801: "Ni II"}


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lam, flux, err, start = load_target()
    ion, bins = load_lines(lam)
    raw_w, raw_f = np.loadtxt(RAW).T
    raw_w = raw_w / (1.0 + CZ / 299792.458)
    keep = (raw_w > lam.min() - 5) & (raw_w < lam.max() + 5)
    scale = np.median(flux) / np.median(np.interp(lam, raw_w, raw_f))
    rows = [json.loads(l) for l in (ROOT / "benchmarks/results.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("test") == "sn2011fe_gmos_20110913"
            and r.get("host") == platform.node()]  # a race is run on one machine
    # Latest row for SYNAPPS and for each synjax run (by tag); --tags a,b picks synjax runs.
    key = lambda r: "synapps" if r["code"] == "synapps" else f"synjax {r.get('tag', 'warp-free')}"
    last = {key(r): r for r in rows}
    if option("tags"):
        last = {k: r for k, r in last.items()
                if k == "synapps" or k.split(" ", 1)[1] in option("tags").split(",")}
    fine = jnp.linspace(lam.min(), lam.max(), 1200)
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(10, 6.5), height_ratios=[3, 1])
    a.plot(raw_w[keep], raw_f[keep] * scale, color="0.75", lw=0.8, label="GMOS, 2011 Sep 13")
    a.plot(lam, flux, ".", color="k", ms=3, label="fitted points (10 A)")
    palette = ["#00798c", "#edae49", "#66a182", "#2e4057"]
    colours = {k: ("#d1495b" if k == "synapps" else palette[i % len(palette)])
               for i, k in enumerate(k for k in last if k != "synapps")}
    colours["synapps"] = "#d1495b"
    for code, r in last.items():
        p = {**FIXED, **{k: np.asarray(v) for k, v in r["best"].items()}}  # warp included
        model = np.asarray(spectrum(p, fine, ion, bins=bins, **SPEC_KW))
        on_pts = np.asarray(spectrum(p, jnp.asarray(lam), ion, bins=bins, **SPEC_KW))
        label = (f"{'SYNAPPS' if code == 'synapps' else code}: chi2 {r['chi2']:.0f}, "
                 f"{r['wall_s'] / 60:.0f} min, {r['cpu_s'] / 3600:.1f} CPU h, {r['runs']} model runs"
                 + (" (stopped, not converged)" if r.get("status", "").startswith("stopped") else ""))
        a.plot(fine, model, color=colours[code], lw=1.4, label=label)
        b.plot(lam, flux / on_pts - 1, ".", ms=3, color=colours[code])
    for lo, hi in MASKS:
        for ax in (a, b):
            ax.axvspan(lo / (1 + CZ / 299792.458), hi / (1 + CZ / 299792.458), color="0.92", zorder=0)
    a.set_ylabel("Flux (scaled)")
    a.set_title("SN 2011fe, +3 d: SYNAPPS and synjax fits with the same 12 ions and 41 free parameters")
    a.legend(fontsize=8)
    b.axhline(0, color="0.5", lw=0.5)
    b.set_ylim(-0.25, 0.25)
    b.set_ylabel("data / model - 1")
    b.set_xlabel("Rest wavelength (A)")
    fig.tight_layout()
    out = ROOT / "benchmarks/plots/sn2011fe_race.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(out)
    plot_progress(last, colours)
    # Parameter table
    print(f"{'':10s}" + "".join(f"{c:>22s}" for c in last))
    for k in ("v_phot", "t_phot", "a0", "a1", "a2"):
        print(f"{k:10s}" + "".join(f"{float(np.asarray(r['best'][k])):22.4g}" for r in last.values()))
    for i, z in enumerate(IONS):
        cells = "".join(f"{np.asarray(r['best']['log_tau'])[i]:7.2f} {np.asarray(r['best']['v_min'])[i]:7.0f} "
                        f"{np.asarray(r['best']['v_e'])[i]:6.0f}" for r in last.values())
        print(f"{ION_NAMES[z]:10s}{cells}")


def plot_progress(last, colours):
    """Best chi2 so far against wall-clock time, for both codes."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if "synapps" in last:
        # The cache lists runs in the order they finished, at a near-steady rate, so
        # run i finished at about wall * i / N.
        f = np.array([fx[0] for fx in synapps_trace()])
        t = last["synapps"]["wall_s"] * np.arange(1, f.size + 1) / f.size
        ax.plot(t / 60, np.minimum.accumulate(f) ** 2, color=colours["synapps"],
                label="SYNAPPS (pattern search, 10 cores)")
    for code, r in last.items():
        if code == "synapps":
            continue
        t0, ts, cs = 0.0, [], []
        for st in r["stages"]:
            t0 += st["compile_s"]  # compilation counts against synjax
            if not st["trace"]:
                continue
            tt, cc = np.array(st["trace"]).T
            ts.append(t0 + tt); cs.append(cc)
            ax.axvline((t0 + tt[-1]) / 60, color=colours[code], lw=0.5, ls=":")
            t0 += st["wall_s"]
        ax.plot(np.concatenate(ts) / 60, np.minimum.accumulate(np.concatenate(cs)),
                color=colours[code], label=f"{code} (L-BFGS, exact gradients)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Wall-clock time (min)")
    ax.set_ylabel("Best chi2 so far")
    ax.set_title("SN 2011fe: how fast each code improves the fit")
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = ROOT / "benchmarks/plots/sn2011fe_progress.png"
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    {"prepare": prepare, "synapps": run_synapps, "synjax": run_synjax,
     "laplace": run_laplace, "plot": plot,
     "synapps-stopped": record_stopped_synapps}[sys.argv[1]]()
