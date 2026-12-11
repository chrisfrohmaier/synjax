"""Figures and tables for the SN 2011fe race report.

Reads the race's results (benchmarks/results.jsonl, rows from this host), best fits
and Laplace files (benchmarks/runs/sn2011fe/), runs SYN++ on every best fit, and
writes PNG figures and data.json into benchmarks/plots/report/, beside a copy of
benchmarks/report_2011fe.html (the page that shows them).

    .venv/bin/python benchmarks/report_2011fe.py [--draws N]

Run it on the GPU: the error band needs N (default 300) model runs.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import race_2011fe as R  # noqa: E402
from synjax import spectrum, spectrum_residuals  # noqa: E402
from synjax.inference import solve_warp  # noqa: E402
from synjax.transfer import WARP_PIVOT  # noqa: E402

OUT = R.ROOT / "benchmarks/plots/report"
IMG = OUT / "img"
SYNPP = Path.home() / "local/bin/syn++"
ION = [R.ION_NAMES[z] for z in R.IONS]
REST = 1.0 + R.CZ / 299792.458

# Runs in the order they are drawn and listed; colours from the dataviz reference
# palette in fixed slot order. Converged runs share their parent's colour, dashed.
RUNS = [
    ("synapps", "SYNAPPS, 23 CPU workers", "#f47230", "-"),
    ("gpu-warp-free", "synjax GPU, warp searched", "#257de0", "-"),
    ("gpu-warp-solve", "synjax GPU, warp solved", "#00a383", "-"),
    ("cpu-warp-free", "synjax CPU, warp searched", "#6a4ce2", ":"),
    ("gpu-warp-free-conv", "synjax GPU, warp searched, run on", "#257de0", "--"),
    ("gpu-warp-solve-conv", "synjax GPU, warp solved, run on", "#00a383", "--"),
]
MAIN = "gpu-warp-solve-conv"  # carries the error band, per-ion breakdown and corner
SYNPP_GRID = dict(n_v=100, n_mu=10)
FEATURES = [("Si II 4130", 3950, 4200), ("S II W", 5150, 5550), ("Si II 5972", 5600, 5950),
            ("Si II 6355", 5900, 6450), ("O I 7774", 7300, 7800), ("Ca II IR", 7800, 8800)]
INK, INK2, GRID = "#1a1a1a", "#666666", "#e2e0dc"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 170, "savefig.bbox": "tight", "figure.facecolor": "white"})


def option(name, default):
    flag = f"--{name}"
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


# ---------------------------------------------------------------- inputs

def load_runs():
    """Latest results row and best fit for each run in RUNS that exists on this host."""
    import platform
    rows = [json.loads(l) for l in (R.ROOT / "benchmarks/results.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("test") == "sn2011fe_gmos_20110913" and r.get("host") == platform.node()]
    last = {("synapps" if r["code"] == "synapps" else r["tag"]): r for r in rows}
    runs = {}
    for key, label, colour, ls in RUNS:
        if key not in last:
            continue
        r = last[key]
        best = {k: np.asarray(v, float) for k, v in r["best"].items()}
        lap = R.RUN / f"laplace_{key}.json"
        runs[key] = dict(label=label, colour=colour, ls=ls, row=r, best=best,
                         laplace=json.loads(lap.read_text()) if lap.exists() else None)
        if runs[key]["laplace"] is not None:
            runs[key]["laplace"].setdefault("fixed", [False] * len(runs[key]["laplace"]["labels"]))
    return runs


def params(best):
    return {**{k: jnp.asarray(v) for k, v in R.FIXED.items()}, **{k: jnp.asarray(v) for k, v in best.items()}}


def warp(best, lam):
    x = lam / WARP_PIVOT - 1.0
    return best["a0"] + x * (best["a1"] + x * best["a2"])


def run_synpp(best, lam_lo, lam_hi, step, name):
    """SYN++'s spectrum for one best fit, with the race's SYN++ settings."""
    k1 = lambda v: np.round(np.atleast_1d(v) / 1e3, 8).tolist()
    c = dict(output=dict(min_wl=float(lam_lo), max_wl=float(lam_hi), wl_step=float(step)),
             grid=dict(bin_width=0.3, v_size=100, v_outer_max=R.V_OUTER / 1e3),
             opacity=dict(line_dir=f"{R.find_es_data()}/lines", ref_file=f"{R.find_es_data()}/refs.dat",
                          form="exp", v_ref=R.V_REF / 1e3, log_tau_min=-7.0),
             source=dict(mu_size=10), spectrum=dict(p_size=60, flatten=False),
             setups=[dict(a0=float(best["a0"]), a1=float(best["a1"]), a2=float(best["a2"]),
                          v_phot=float(best["v_phot"]) / 1e3, v_outer=R.V_OUTER / 1e3,
                          t_phot=float(best["t_phot"]) / 1e3, ions=R.IONS, active=[True] * R.K,
                          log_tau=np.round(best["log_tau"], 8).tolist(), v_min=k1(best["v_min"]),
                          v_max=k1(R.FIXED["v_max"]), aux=k1(best["v_e"]), temp=k1(R.FIXED["t_exc"]))])
    f = OUT / "synpp" / f"{name}.yaml"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(yaml.safe_dump(c, default_flow_style=None, sort_keys=False, width=200))
    out = subprocess.run([str(SYNPP), str(f)], capture_output=True, text=True, check=True).stdout
    d = np.array([[float(x) for x in l.split()[:2]] for l in out.splitlines() if l.strip() and not l.startswith("#")])
    return d[:, 0], d[:, 1]


def gap(x, *ys, step=15.0):
    """x and ys with a NaN put in every jump of more than step in x, so lines stop at masked gaps."""
    cut = np.flatnonzero(np.diff(x) > step) + 1
    return [np.insert(np.asarray(a, float), cut, np.nan) for a in (x, *ys)]


def chi2(model, flux, err):
    return float(np.sum(((model - flux) / err) ** 2))


# ---------------------------------------------------------------- figures

def masks(ax):
    for lo, hi in R.MASKS:
        ax.axvspan(lo / REST, hi / REST, color="#f1efeb", zorder=0, lw=0)


def fig_fits(runs, lam, flux, err, fine, out):
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(11, 7), height_ratios=[3, 1.2])
    a.fill_between(*gap(lam, flux - err, flux + err), color="#d9d6d0", lw=0, step="mid", label="data ± 1σ (2%)")
    a.plot(*gap(lam, flux), color=INK, lw=0.9, drawstyle="steps-mid", label="SN 2011fe, GMOS, 2011 Sep 13 (10 Å bins)")
    for key, r in runs.items():
        a.plot(fine, r["fine"], color=r["colour"], ls=r["ls"], lw=1.4,
               label=f"{r['label']}: χ² {r['chi2_jax']:,.0f}")
        b.plot(*gap(lam, (flux - r["model"]) / err), color=r["colour"], ls=r["ls"], lw=1.0)
    for ax in (a, b):
        masks(ax)
    a.set_ylabel("Flux (scaled)")
    a.set_title("Best fits to SN 2011fe, 12 ions, 41 free parameters (synjax model, SYN++ grid)", loc="left")
    a.legend(fontsize=8, loc="upper right")
    b.axhline(0, color=INK2, lw=0.6)
    b.set_ylabel("(data − model) / σ")
    b.set_xlabel("Rest wavelength (Å); grey bands masked")
    fig.savefig(out)
    plt.close(fig)


def fig_zoom(runs, lam, flux, err, fine, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, (name, lo, hi) in zip(axes.ravel(), FEATURES):
        m, mf = (lam >= lo) & (lam <= hi), (fine >= lo) & (fine <= hi)
        ax.fill_between(*gap(lam[m], (flux - err)[m], (flux + err)[m]), color="#d9d6d0", lw=0, step="mid")
        ax.plot(*gap(lam[m], flux[m]), color=INK, lw=0.9, drawstyle="steps-mid")
        for r in runs.values():
            ax.plot(fine[mf], r["fine"][mf], color=r["colour"], ls=r["ls"], lw=1.3)
        masks(ax)
        ax.set_xlim(lo, hi)
        ax.set_title(name, loc="left", fontsize=10)
    handles = [plt.Line2D([], [], color=INK, lw=0.9)] + [plt.Line2D([], [], color=r["colour"], ls=r["ls"])
                                                          for r in runs.values()]
    fig.legend(handles, ["data"] + [r["label"] for r in runs.values()], loc="lower center",
               ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.supxlabel("Rest wavelength (Å)", y=0.03)
    fig.supylabel("Flux (scaled)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out)
    plt.close(fig)


def fig_unwarped(runs, lam, flux, fine, out):
    keys = list(runs)
    fig, axes = plt.subplots(len(keys), 1, sharex=True, figsize=(11, 1.9 * len(keys) + 0.6))
    for ax, key in zip(np.atleast_1d(axes), keys):
        r = runs[key]
        ax.plot(*gap(lam, flux / warp(r["best"], lam)), color=INK, lw=0.9, drawstyle="steps-mid")
        ax.plot(fine, r["fine"] / warp(r["best"], fine), color=r["colour"], ls=r["ls"], lw=1.3)
        masks(ax)
        b = r["best"]
        ax.set_title(f"{r['label']}:  T_phot {float(b['t_phot']):,.0f} K,  a0 {float(b['a0']):.2f}, "
                     f"a1 {float(b['a1']):.2f}, a2 {float(b['a2']):.2f}", loc="left", fontsize=9)
    fig.supylabel("Flux / warp")
    np.atleast_1d(axes)[-1].set_xlabel("Rest wavelength (Å); black: data divided by that fit's warp")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_ions(r, lam, flux, fine, ion, bins, out):
    """Each ion alone (others switched off), normalised, offset; full model and data on top."""
    p = params(r["best"])
    flat_all = np.asarray(spectrum(p, jnp.asarray(fine), ion, bins=bins, flatten=True, **SYNPP_GRID, **kw()))
    flat_pts = np.asarray(spectrum(p, jnp.asarray(lam), ion, bins=bins, flatten=True, **SYNPP_GRID, **kw()))
    cont = r["model"] / flat_pts  # warp times continuum, at the data points
    fig, ax = plt.subplots(figsize=(11, 11))
    step = 0.7
    ax.plot(*gap(lam, flux / cont), color=INK, lw=0.9, drawstyle="steps-mid", label="data / (warp × continuum)")
    ax.plot(fine, flat_all, color=r["colour"], lw=1.4, label="all twelve ions")
    for i, name in enumerate(ION):
        lt = np.full(R.K, -20.0)
        lt[i] = r["best"]["log_tau"][i]
        one = np.asarray(spectrum({**p, "log_tau": jnp.asarray(lt)}, jnp.asarray(fine), ion, bins=bins,
                                  flatten=True, **SYNPP_GRID, **kw()))
        y0 = -step * (i + 1)
        ax.plot(fine, one + y0, color="#555555", lw=1.0)
        ax.text(fine[-1] + 40, 1 + y0, f"{name}  ({r['best']['log_tau'][i]:+.2f})", va="center", fontsize=9, color=INK)
    masks(ax)
    ax.set_xlim(fine[0], fine[-1] + 900)
    ax.set_yticks([])
    ax.set_xlabel("Rest wavelength (Å)")
    ax.set_title(f"What each ion does in the {r['label']} fit (flattened; log τ at 10,000 km/s in brackets)", loc="left")
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(out)
    plt.close(fig)


def draw_band(r, lam, flux, err, ion, bins, n, seed=0):
    """Spectra at n parameter sets drawn from the Laplace Gaussian (held parameters
    held, draws clipped to the bounds), with the warp solved for each draw if the
    fit solved it."""
    lap = r["laplace"]
    labels, value, cov = lap["labels"], np.array(lap["value"]), np.array(lap["cov"])
    solve = r["row"]["options"]["warp"] == "solve"
    box = R.box_for("solve" if solve else "free")
    resid = jax.jit(spectrum_residuals(lam, flux, err, ion, warp="solve" if solve else "free",
                                       bins=bins, **SYNPP_GRID, **kw()))
    rng = np.random.default_rng(seed)
    keep = ~np.array(lap["fixed"])
    out = []
    lo = np.concatenate([np.broadcast_to(box.lo[k], np.shape(box.lo[k])).ravel() for k in box.names])
    hi = np.concatenate([np.broadcast_to(box.hi[k], np.shape(box.hi[k])).ravel() for k in box.names])
    for _ in range(n):
        x = value.copy()
        x[keep] = rng.multivariate_normal(value[keep], cov[np.ix_(keep, keep)])
        x = np.clip(x, lo, hi)
        q = {**r["best"]}
        for k in box.names:
            q[k] = x[box.slices[k]].reshape(np.shape(box.lo[k]))
        out.append(np.asarray(resid(params(q))) * err + flux)
    return np.array(out)


def fig_band(r, lam, flux, err, draws, out):
    lo1, hi1 = np.percentile(draws, [15.87, 84.13], axis=0)
    lo2, hi2 = np.percentile(draws, [2.28, 97.72], axis=0)
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(11, 6.5), height_ratios=[3, 1.2])
    a.plot(*gap(lam, flux), color=INK, lw=0.9, drawstyle="steps-mid", label="data")
    a.fill_between(*gap(lam, lo2, hi2), color=r["colour"], alpha=0.25, lw=0, label="model, 2σ")
    a.fill_between(*gap(lam, lo1, hi1), color=r["colour"], alpha=0.5, lw=0, label="model, 1σ")
    a.plot(*gap(lam, r["model"]), color=r["colour"], lw=1.2, label="best fit")
    b.fill_between(*gap(lam, (lo2 - r["model"]) / err, (hi2 - r["model"]) / err), color=r["colour"], alpha=0.25, lw=0)
    b.fill_between(*gap(lam, (lo1 - r["model"]) / err, (hi1 - r["model"]) / err), color=r["colour"], alpha=0.5, lw=0)
    b.plot(*gap(lam, (flux - r["model"]) / err), color=INK, lw=0.8)
    for ax in (a, b):
        masks(ax)
    a.set_title(f"{r['label']}: spread of the model over {len(draws)} draws from the Laplace covariance",
                loc="left")
    a.set_ylabel("Flux (scaled)")
    a.legend(fontsize=8)
    b.axhline(0, color=INK2, lw=0.6)
    b.set_ylabel("relative to best fit / σ")
    b.set_xlabel("Rest wavelength (Å); black: (data − best fit) / σ")
    fig.savefig(out)
    plt.close(fig)
    return float(np.median((hi1 - lo1) / 2 / r["model"]))


CORNER = [("v_phot", "v_phot (km/s)"), ("t_phot", "T_phot (K)"),
          ("log_tau[4]", "log τ Si II"), ("v_min[4]", "v_min Si II"), ("v_e[4]", "v_e Si II"),
          ("log_tau[7]", "log τ Ca II"), ("v_min[7]", "v_min Ca II"), ("v_e[7]", "v_e Ca II")]


def fig_corner(r, synapps, out):
    lap = r["laplace"]
    labels, value, sigma, cov = lap["labels"], np.array(lap["value"]), np.array(lap["sigma"]), np.array(lap["cov"])
    sel = [(labels.index(k), name) for k, name in CORNER if k in labels and not lap["fixed"][labels.index(k)]]
    n = len(sel)
    sp = None
    if synapps is not None:
        b = synapps["best"]
        def pick(lab):
            k, _, i = lab.partition("[")
            v = np.atleast_1d(b[k])
            return float(v[int(i[:-1])] if i else v[0])
        sp = [pick(labels[j]) for j, _ in sel]
    fig, axes = plt.subplots(n, n, figsize=(1.55 * n + 1, 1.55 * n + 1))
    for row in range(n):
        for col in range(n):
            ax = axes[row, col]
            ax.grid(False)
            i, j = sel[col][0], sel[row][0]
            if col > row:
                ax.axis("off")
                continue
            xs = np.linspace(value[i] - 4 * sigma[i], value[i] + 4 * sigma[i], 200)
            ax.set_xlim(xs[0], xs[-1])
            if row == col:
                ax.plot(xs, np.exp(-0.5 * ((xs - value[i]) / sigma[i]) ** 2), color=r["colour"], lw=1.3)
                ax.set_yticks([])
                ax.set_title(f"{sel[col][1]}\n{num(value[i])} ± {num(sigma[i])}"
                             + (f"\nSYNAPPS {num(sp[col])}" if sp else ""), fontsize=7.5)
                if sp:
                    mark(ax, sp[col], xs[0], xs[-1], vertical=True)
            else:
                c = cov[np.ix_([i, j], [i, j])]
                w, v = np.linalg.eigh(c)
                ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
                for k, alpha in ((2, 0.25), (1, 0.55)):
                    ax.add_patch(Ellipse((value[i], value[j]), 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]),
                                         angle=ang, color=r["colour"], alpha=alpha, lw=0))
                ax.set_ylim(value[j] - 4 * sigma[j], value[j] + 4 * sigma[j])
                ax.plot(value[i], value[j], "+", color=INK, ms=5)
                if sp:
                    mark2(ax, sp[col], sp[row])
            ax.tick_params(labelsize=6)
            if row < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(sel[col][1], fontsize=7.5)
            if col > 0 or row == 0:
                ax.set_yticklabels([]) if row != col else None
            elif col == 0:
                ax.set_ylabel(sel[row][1], fontsize=7.5)
    fig.suptitle(f"{r['label']}: Laplace 1σ and 2σ contours; orange marks show where SYNAPPS's fit lies"
                 " (arrows: off the panel)", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def num(x):
    """Short form: thousands with commas, small numbers to three significant figures."""
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3g}"


def mark(ax, x, lo, hi, vertical):
    if lo <= x <= hi:
        ax.axvline(x, color="#f47230", lw=1.2)
    else:
        ax.annotate("", xy=(hi if x > hi else lo, 0.5), xytext=(0.5 * (lo + hi) + (0.3 if x > hi else -0.3) * (hi - lo), 0.5),
                    arrowprops=dict(arrowstyle="->", color="#f47230", lw=1.2))


def mark2(ax, x, y):
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    if x0 <= x <= x1 and y0 <= y <= y1:
        ax.plot(x, y, "o", color="#f47230", ms=4)
        return
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    dx, dy = (x - cx) / (x1 - x0), (y - cy) / (y1 - y0)
    s = 0.45 / max(abs(dx), abs(dy))
    ax.annotate("", xy=(cx + s * dx * (x1 - x0), cy + s * dy * (y1 - y0)),
                xytext=(cx + 0.25 * s * dx * (x1 - x0), cy + 0.25 * s * dy * (y1 - y0)),
                arrowprops=dict(arrowstyle="->", color="#f47230", lw=1.1))


def progress(runs):
    """(minutes, best chi2 so far) for every run; SYNAPPS times spread evenly over its wall time."""
    curves = {}
    for key, r in runs.items():
        row = r["row"]
        if key == "synapps":
            f = np.array([fx[0] for fx in R.synapps_trace()])
            t = row["wall_s"] * np.arange(1, f.size + 1) / f.size
            curves[key] = (t, np.minimum.accumulate(f) ** 2)
            continue
        t0, ts, cs = 0.0, [], []
        for st in row["stages"]:
            t0 += st["compile_s"]
            if st["trace"]:
                tt, cc = np.array(st["trace"]).T
                ts.append(t0 + tt)
                cs.append(cc)
            t0 += st["wall_s"]
        curves[key] = (np.concatenate(ts), np.minimum.accumulate(np.concatenate(cs)))
    return curves


def fig_progress(runs, curves, target, out):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for key, (t, c) in curves.items():
        r = runs[key]
        ax.plot(t, c, color=r["colour"], ls=r["ls"], lw=1.6, label=r["label"])
        hit = np.flatnonzero(c <= target)
        if key != "synapps" and hit.size:
            ax.plot(t[hit[0]], c[hit[0]], "o", color=r["colour"], ms=5)
    ax.axhline(target, color="#f47230", lw=0.8, ls="--")
    ax.text(1.5, target * 1.04, f"SYNAPPS's final χ² ({target:,.0f})", color=INK, fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, None)
    ax.set_xlabel("Wall-clock time (s), compilation included; dots: SYNAPPS's final χ² passed")
    ax.set_ylabel("Best χ² so far (own model)")
    ax.set_title("How fast each fit improves", loc="left")
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(out)
    plt.close(fig)


def fig_synpp(runs, lam, out):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for r in runs.values():
        ax.plot(*gap(lam, (r["synpp"] - r["model"]) / np.median(r["synpp"])), color=r["colour"], ls=r["ls"], lw=1.0,
                label=r["label"])
    masks(ax)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_ylabel("(SYN++ − synjax) / median")
    ax.set_xlabel("Rest wavelength (Å)")
    ax.set_title("The two codes' spectra at each best fit", loc="left")
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(out)
    plt.close(fig)


def kw():
    return {k: v for k, v in R.SPEC_KW.items() if k != "flatten"}


# ---------------------------------------------------------------- main

def main():
    IMG.mkdir(parents=True, exist_ok=True)
    lam, flux, err, _ = R.load_target()
    ion, bins = R.load_lines(lam)
    runs = load_runs()
    fine = np.arange(lam.min(), lam.max() + 0.1, 5.0)
    syn_target = R.RUN / "synapps/target.fit"
    for key, r in runs.items():
        p = params(r["best"])
        r["model"] = np.asarray(spectrum(p, jnp.asarray(lam), ion, bins=bins, flatten=False, **SYNPP_GRID, **kw()))
        r["fine"] = np.asarray(spectrum(p, jnp.asarray(fine), ion, bins=bins, flatten=False, **SYNPP_GRID, **kw()))
        w, f = run_synpp(r["best"], lam.min(), lam.max(), 10.0, key)
        r["synpp"] = np.interp(lam, w, f)
        r["chi2_jax"], r["chi2_synpp"] = chi2(r["model"], flux, err), chi2(r["synpp"], flux, err)
        print(f"{key:22s} chi2 synjax {r['chi2_jax']:9.1f}  SYN++ {r['chi2_synpp']:9.1f}", flush=True)
    fig_fits(runs, lam, flux, err, fine, IMG / "fits.png")
    fig_zoom(runs, lam, flux, err, fine, IMG / "zoom.png")
    fig_unwarped(runs, lam, flux, fine, IMG / "unwarped.png")
    main = runs.get(MAIN) or runs["gpu-warp-solve"]
    fig_ions(main, lam, flux, fine, ion, bins, IMG / "ions.png")
    target = runs["synapps"]["row"]["chi2"]
    curves = progress(runs)
    fig_progress(runs, curves, target, IMG / "progress.png")
    fig_synpp(runs, lam, IMG / "synpp_vs_synjax.png")
    band = None
    if main["laplace"]:
        draws = draw_band(main, lam, flux, err, ion, bins, int(option("draws", "300")))
        band = fig_band(main, lam, flux, err, draws, IMG / "band.png")
        fig_corner(main, runs.get("synapps"), IMG / "corner.png")

    # data.json: every number the page shows
    table = []
    for key, r in runs.items():
        row = r["row"]
        t, c = curves[key]
        hit = np.flatnonzero(c <= target)
        stop = row.get("status") or "; ".join(f"{s['stage']}: {s['message']}" for s in row["stages"])
        table.append(dict(key=key, label=r["label"], colour=r["colour"], wall_s=row["wall_s"],
                          cpu_h=row["cpu_s"] / 3600, runs=row["runs"], chi2_own=row["chi2"],
                          chi2_jax=r["chi2_jax"], chi2_synpp=r["chi2_synpp"], stop=stop,
                          t_target=float(t[hit[0]]) if hit.size and key != "synapps" else None,
                          runs_target=int(hit[0] + 1) if hit.size and key != "synapps" else None,
                          compile_s=row.get("compile_s"), device=row.get("device"),
                          best={k: np.asarray(v).tolist() for k, v in r["best"].items()},
                          laplace=r["laplace"] and {k: r["laplace"][k] for k in
                                                    ("labels", "value", "sigma", "at_edge", "fixed")}))
    bounds = {k: [np.asarray(v[0]).tolist(), np.asarray(v[1]).tolist()] for k, v in R.BOUNDS.items()}
    fit_check = R.RUN / "synapps/target.fit"
    d = np.loadtxt(fit_check)
    data = dict(runs=table, ions=ION, bounds=bounds, main=MAIN if MAIN in runs else "gpu-warp-solve",
                band_median_1sigma=band, synapps_fit_file_chi2=chi2(np.interp(lam, d[:, 0], d[:, 1]), flux, err),
                n_points=int(lam.size), lam=[float(lam.min()), float(lam.max())], t_exc=R.FIXED["t_exc"].tolist(),
                gpu=str(jax.devices()[0].device_kind), n_draws=int(option("draws", "300")) if band else 0)
    (OUT / "data.json").write_text(json.dumps(data, indent=1, default=lambda a: np.asarray(a).tolist()))
    page = R.ROOT / "benchmarks/report_2011fe.html"
    if page.exists():
        shutil.copy(page, OUT / "index.html")
    write_markdown(data, OUT / "report.md")
    print(f"wrote {OUT}")


# ---------------------------------------------------------------- Markdown

STOPS = [("STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT", "run cap"),
         ("CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH", "converged"),
         ("CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_PGTOL", "converged (gradient zero)")]


def write_markdown(D, path):
    """The report as Markdown, from data.json; the text follows report_2011fe.html."""
    import re
    D = json.loads(json.dumps(D, default=lambda a: np.asarray(a).tolist()))
    runs = {r["key"]: r for r in D["runs"]}
    sp, gpu, gfree = runs["synapps"], runs["gpu-warp-solve"], runs["gpu-warp-free"]
    main = runs.get(D["main"])
    best = min((r for r in D["runs"] if r["key"] != "synapps"), key=lambda r: r["chi2_synpp"])
    f0 = lambda x: "–" if x is None else f"{x:,.0f}"
    dur = lambda s: "–" if s is None else f"{s:.0f} s" if s < 120 else f"{s / 60:.0f} min" if s < 7200 else f"{s / 3600:.1f} h"
    def stop(t):
        for a, b in STOPS:
            t = t.replace(a, b)
        return re.sub(r"stopped: time limit of \d+ s", "time budget", t)
    speed = sp["wall_s"] / gpu["t_target"]
    ions = D["ions"]
    nice = lambda lab: (lambda m: f"{m[1]} {ions[int(m[2])]}" if m else lab)(re.match(r"(\w+)\[(\d+)\]", lab))
    L = []
    w = L.append
    w("# SN 2011fe: synjax fits in seconds what SYNAPPS fits in an hour and a half\n")
    w("One spectrum, twelve ions, 41 free parameters, the same start, bounds and data for both codes. "
      "synjax is a differentiable JAX rewrite of SYN++ that fits with exact gradients on a GPU.\n")
    w("| | |\n|---|---|")
    w(f"| **{f0(gpu['t_target'])} s** | synjax on the GPU to reach SYNAPPS's final χ² (warp solved; {f0(gfree['t_target'])} s searched) |")
    w(f"| **{sp['wall_s'] / 60:.0f} min** | SYNAPPS to converge, on {f0(sp['cpu_h'])} CPU-hours |")
    w(f"| **{speed:,.0f}×** | faster to the same χ² |")
    w(f"| **{best['chi2_synpp'] / sp['chi2_synpp']:.2f}** | of SYNAPPS's χ² at synjax's best fit, both scored by SYN++ |\n")
    w("**For a slide**\n")
    w("> SN 2011fe, 12 ions, 41 parameters, same data, start and bounds, one desktop.  ")
    w(f"> SYNAPPS (24 CPU cores): converges in {sp['wall_s'] / 60:.0f} min, χ² {f0(sp['chi2_synpp'])}.  ")
    w(f"> synjax (one RTX 4090): passes that in {f0(gpu['t_target'])} s and stops at χ² {f0(best['chi2_synpp'])} "
      f"(both scored by SYN++), {speed:,.0f}× faster.  ")
    w("> Exact gradients also give error bars and correlations in about a minute.\n")
    w("![Best chi2 so far against wall-clock time](img/progress.png)\n")
    w("*Best χ² so far against wall-clock time, log scales. Each code is scored by its own model. Dots mark where a "
      "synjax run passes SYNAPPS's final χ². SYNAPPS's times are spread evenly over its run, since its cache records "
      "order, not time.*\n")

    w("## Set-up\n")
    w(f"**Data.** Gemini-N/GMOS spectrum of SN 2011fe from 2011 September 13, moved to the rest frame (cz = 241 km/s), "
      f"cut to {f0(D['lam'][0])} to {f0(D['lam'][1])} Å and averaged into {D['n_points']} bins of 10 Å, with chip gaps "
      "and telluric bands masked. Errors are 2% of the flux at every point, so χ² measures shape, not noise.\n")
    w("**Model.** Both codes use SYN++'s model: " + ", ".join(ions[:-1]) + f" and {ions[-1]}, exponential optical-depth "
      "profiles, SYN++'s line lists (684,641 lines), unflattened flux with the quadratic warp. Free: log τ, v_min and "
      "v_e for each ion, v_phot, T_phot and the warp a0, a1, a2. Fixed: each ion's T_exc and v_max = 30,000 km/s.\n")
    w("**Machine.** One desktop: Intel i9-14900K (8 fast and 16 slow cores) and an NVIDIA RTX 4090, which runs double "
      "precision at 1/64 of its single-precision speed. Every run had the same budget, 17,294 s.\n")
    w("**What synjax changes.** synjax rewrites SYN++ in JAX, so the code that makes a spectrum also gives the exact "
      "derivative of χ² with respect to every parameter. It matches SYN++ to 0.009 to 0.020 of the flux. SYN++'s "
      "hard velocity edges become 50 km/s soft ones, so the derivatives exist.\n")
    w("- **Optimiser.** L-BFGS-B with exact gradients, where SYNAPPS uses APPSPACK's pattern search with no gradients.")
    w("- **Two grids.** synjax fits first on a cheap source-function grid (50 × 5), then on SYN++'s own (100 × 10).")
    w("- **Warp solved** (an option, off by default). At each model run, the a0, a1, a2 that fit best follow from three "
      "linear equations, so the search drops them.")
    w("- **Error bars.** The Laplace approximation, C = (JᵀJ)⁻¹, from 41 forward-mode derivatives at the best fit. "
      "This takes about a minute.\n")

    w("## Run time\n")
    w("synjax passes SYNAPPS's final χ² within the first minute on the GPU and goes on to a fit with less than half "
      "SYNAPPS's χ². Wall times include compilation. CPU-hours for the GPU runs count only the host processor. "
      "“Run on” rows are later fits with higher run caps, to show where synjax stops when the caps do not cut it short.\n")
    w("| Run | Wall time | CPU-hours | Model runs | To SYNAPPS's χ² | Speed-up | Final χ² (own model) | Stopped by |")
    w("|---|--:|--:|--:|--:|--:|--:|---|")
    for r in D["runs"]:
        to = dur(r["wall_s"]) if r["key"] == "synapps" else (f"{dur(r['t_target'])} ({r['runs_target']} runs)" if r["t_target"] else "–")
        sx = f"{sp['wall_s'] / r['t_target']:,.0f}×" if r["t_target"] else "–"
        w(f"| {r['label']} | {dur(r['wall_s'] + (r['compile_s'] or 0))} | {r['cpu_h']:.1f} | {f0(r['runs'])} | {to} | {sx} "
          f"| {f0(r['chi2_own'])} | {stop(r['stop'])} |")
    w("\nSpeed-up: SYNAPPS's wall time to its final χ² divided by synjax's time to pass that χ².\n")

    w("## The fits\n")
    w("Every best fit, drawn with the synjax model on SYN++'s grid. Grey bands are masked.\n")
    for img, cap in [("fits", "The data (black, grey band ±1σ) and every best fit, with residuals in units of σ below."),
                     ("zoom", "Close-ups: Si II λ4130, the S II “W”, Si II λ5972, Si II λ6355, O I λ7774 and the Ca II infrared triplet."),
                     ("unwarped", "The warp divided out. In each panel the data and the model are divided by that fit's warp "
                                  "polynomial, so the line profiles can be compared without the continuum shape the warp sets. "
                                  "The panel titles show how differently the fits split the continuum between T_phot and the warp."),
                     ("ions", "What each ion does in the main synjax fit" + (f" ({main['label']})" if main else "") +
                              ". Each trace keeps one ion and switches the other eleven off. All traces are normalised to "
                              "the continuum and offset.")]:
        w(f"![{img}](img/{img}.png)\n\n*{cap}*\n")

    w("## Same-model check\n")
    w("The two codes' spectra differ slightly, so their χ² values are not directly comparable. We therefore ran SYN++ "
      "itself at every best fit and scored the result against the same data. synjax's fits stay well ahead on SYN++'s "
      "own scoring, so the gain comes from the search, not from a difference between the models.\n")
    w("| Best fit from | χ², synjax model | χ², SYN++ | SYN++ χ² / SYNAPPS's |\n|---|--:|--:|--:|")
    for r in D["runs"]:
        w(f"| {r['label']} | {f0(r['chi2_jax'])} | {f0(r['chi2_synpp'])} | {r['chi2_synpp'] / sp['chi2_synpp']:.2f} |")
    gap_pc = 100 * abs(sp["chi2_synpp"] / D["synapps_fit_file_chi2"] - 1)
    w(f"\n![SYN++ minus synjax](img/synpp_vs_synjax.png)\n\n*SYN++ minus synjax at each best fit, as a fraction of the "
      f"median flux. SYNAPPS's own fit file gives χ² {f0(D['synapps_fit_file_chi2'])} at its best point, against "
      f"{f0(sp['chi2_synpp'])} when we run SYN++ there. We have not found the cause of this {gap_pc:.1f}% gap.*\n")

    w("## Errors\n")
    w("synjax's gradients make error bars cheap. The Laplace approximation treats χ² near the best fit as a bowl, with "
      "covariance C = (JᵀJ)⁻¹, where J holds the derivatives of the residuals. Some parameters change nothing in the "
      "spectrum: v_min below the photosphere, and every parameter of an ion too weak to see. They make JᵀJ singular and "
      "spoil the other errors, so we hold them at their best values (`laplace(fix=…)`). The remaining errors are "
      "conditional on those held values.\n")
    if main and main["laplace"]:
        lap = main["laplace"]
        held = [nice(l) for l, f in zip(lap["labels"], lap["fixed"]) if f]
        w(f"Held in the {main['label']} fit: {', '.join(held) or 'none'}.\n")
        if D.get("band_median_1sigma"):
            w(f"![band](img/band.png)\n\n*{main['label']}: spread of the model over {D.get('n_draws') or ''} draws from the "
              "Laplace covariance, with the warp solved for each draw. The 1σ band has a median half-width of "
              f"{100 * D['band_median_1sigma']:.2f}% of the flux, below the 2% errors and far below the residuals, which reach 5 to 7σ. "
              "The fit is limited by the model, not by the parameters' uncertainty.*\n")
        w("![corner](img/corner.png)\n\n*Laplace 1σ and 2σ contours for the photosphere and for Si II and Ca II, with "
          "held parameters left out. Orange marks SYNAPPS's best fit; arrows point to values off the panel. These contours "
          "are Gaussian by construction. The next step is to sample the posterior with NUTS, to test where that picture fails.*\n")

    w("## Parameters\n")
    w("v_min and v_e in km/s; log τ at 10,000 km/s. **Bold**: at a bound. *Italic*: held in the Laplace step. "
      "Errors are for the synjax runs with a Laplace file.\n")
    def cell(r, name, i=None):
        v = r["best"].get(name)
        if v is None:
            return "–"
        v = v[i] if i is not None else v
        lo, hi = D["bounds"][name]
        lo, hi = (lo[i], hi[i]) if i is not None and isinstance(lo, list) else (lo, hi)
        edge = abs(v - lo) < 1e-3 * (hi - lo) or abs(v - hi) < 1e-3 * (hi - lo)
        fmt = (lambda x: f"{x:.2f}") if name == "log_tau" or name.startswith("a") else (lambda x: f"{x:,.0f}")
        txt, held = fmt(v), False
        lap = r.get("laplace")
        if lap:
            lab = f"{name}[{i}]" if i is not None else name
            if lab in lap["labels"]:
                j = lap["labels"].index(lab)
                held = lap["fixed"][j]
                s = lap["sigma"][j]
                if not held and s is not None and np.isfinite(s):
                    txt += f" ± {fmt(s)}"
        txt = f"**{txt}**" if edge else txt
        return f"*{txt}*" if held else txt
    short = {"synapps": "SYNAPPS", "gpu-warp-free": "GPU, searched", "gpu-warp-solve": "GPU, solved",
             "cpu-warp-free": "CPU, searched", "gpu-warp-free-conv": "GPU, searched, run on",
             "gpu-warp-solve-conv": "GPU, solved, run on"}
    w("| Parameter | " + " | ".join(short.get(r["key"], r["label"]) for r in D["runs"]) + " |")
    w("|---|" + "--:|" * len(D["runs"]))
    for n, lab in [("v_phot", "v_phot (km/s)"), ("t_phot", "T_phot (K)"), ("a0", "a0"), ("a1", "a1"), ("a2", "a2")]:
        w(f"| {lab} | " + " | ".join(cell(r, n) for r in D["runs"]) + " |")
    for i, ion in enumerate(ions):
        for n, lab in [("log_tau", "log τ"), ("v_min", "v_min"), ("v_e", "v_e")]:
            w(f"| {ion} {lab} | " + " | ".join(cell(r, n, i) for r in D["runs"]) + " |")
    w("")

    page = (R.ROOT / "benchmarks/report_2011fe.html").read_text()
    block = page[page.index('<div id="disagreetext">'):page.index("</div>", page.index('<div id="disagreetext">'))]
    w("## Where the fits differ\n")
    for item in re.findall(r"<(p|li)>(.*?)</\1>", block, flags=re.S):
        text = re.sub(r"<b>(.*?)</b>", r"**\1**", item[1])
        text = re.sub(r"<[^>]+>", "", " ".join(text.split()))
        w(("- " if item[0] == "li" else "") + text + ("\n" if item[0] == "p" else ""))
    w("\n## Reproduce\n")
    w("Branch `fit-speedups` of synjax. The race is `benchmarks/race_2011fe.py` (`synapps`, `synjax [--warp solve] "
      "[--max-runs A,B]`, `laplace --tag T --auto-fix`), with the exact commands in `MAVERICK.md`. "
      "`benchmarks/report_2011fe.py` remakes every figure and table in this report.")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    if "--md-only" in sys.argv:
        write_markdown(json.loads((OUT / "data.json").read_text()), OUT / "report.md")
        print(OUT / "report.md")
    else:
        main()
