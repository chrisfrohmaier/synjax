"""Plot every study in benchmarks/plots/ (git ignores that folder). Skips missing results.

    python benchmarks/studies/plot_studies.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "benchmarks/plots"
JAX, SYN, GREY, TEXT = "#257de0", "#f47230", "#666666", "#191919"
AQUA, VIOLET = "#00b894", "#6a4ce2"
plt.rcParams.update({"axes.edgecolor": GREY, "axes.labelcolor": TEXT, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight"})


def load(name):
    p = PLOTS / name
    return json.loads(p.read_text()) if p.exists() else None


def race():
    rows = [json.loads(l) for l in (ROOT / "benchmarks/results.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r.get("task") == "fit"]
    if not rows:
        return
    for r in rows:  # tell apart synjax fits with cheap settings
        if r["code"] == "synjax" and (r.get("n_v", 100) != 100 or r.get("step", 5) != 5):
            r["code"] = "synjax_cheap"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for test, marker in [("si2_detached", "o"), ("fe2_detached", "s")]:
        label = "Si II" if test.startswith("si2") else "Fe II"
        for code, color, off in [("synapps", SYN, -0.25), ("synjax", JAX, 0.0), ("synjax_cheap", AQUA, 0.25)]:
            rs = [r for r in rows if r["test"] == test and r["code"] == code]
            if not rs:
                continue
            name = {"synapps": "SYNAPPS", "synjax": "synjax", "synjax_cheap": "synjax 50x5, 20 A"}[code]
            axes[0].scatter([r["best"]["v_min"] - 13000 for r in rs], [r["best"]["v_phot"] - 11000 for r in rs],
                            s=70, marker=marker, color=color, edgecolor="white", linewidth=1.5,
                            label=f"{name}, {label}", zorder=3)
            x = 0 if label == "Si II" else 1
            axes[1].scatter([x + off] * len(rs), [r["wall_s"] for r in rs], s=60, marker=marker, color=color,
                            edgecolor="white", linewidth=1.5, zorder=3)
            axes[2].scatter([x + off] * len(rs), [r["runs"] for r in rs], s=60, marker=marker, color=color,
                            edgecolor="white", linewidth=1.5, zorder=3)
    axes[0].axhline(0, color=GREY, lw=0.8)
    axes[0].axvline(0, color=GREY, lw=0.8)
    axes[0].set(xlabel="fitted v_min - truth (km/s)", ylabel="fitted v_phot - truth (km/s)",
                title="Where each fit stopped (one point per start)")
    axes[0].legend(fontsize=8, loc="upper left")
    for ax, ylabel, title in [(axes[1], "wall time per fit (s)", "Time per fit, laptop CPU"),
                              (axes[2], "model runs per fit", "Model runs (SYN++ spectra or synjax gradients)")]:
        ax.set_yscale("log")
        ax.set_xticks([0, 1], ["Si II", "Fe II"])
        ax.set_xlim(-0.6, 1.6)
        ax.set(ylabel=ylabel, title=title)
    axes[2].text(0.02, 0.02, "orange: SYNAPPS   blue: synjax   green: synjax, cheap settings", transform=axes[2].transAxes, color=TEXT, fontsize=8)
    fig.savefig(PLOTS / "1_race.png")
    plt.close(fig)


def landscape():
    p = PLOTS / "landscape.npz"
    if not p.exists():
        return
    d = np.load(p)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.2, 1, 1.1]})
    ax = axes[0]
    ax.step(d["v_min"], d["syn_line"], where="mid", color=SYN, label="SYN++ (what SYNAPPS sees)")
    ax.plot(d["v_min"], d["jx_line"], color=JAX, label="synjax")
    ax.axvline(13000, color=GREY, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set(xlabel="v_min (km/s)", ylabel="chi-squared against the SYN++ spectrum",
           title="Si II: chi-squared along v_min, others at truth")
    ax.legend(loc="upper center")
    ax = axes[1]
    ax.plot(d["v_min"], d["jx_grad"], color=JAX, label="synjax: exact d chi2 / d v_min")
    fd = np.gradient(d["syn_line"], d["v_min"])
    ax.plot(d["v_min"], fd, color=SYN, lw=1, label="SYN++: finite difference (10 km/s)")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(13000, color=GREY, lw=0.8, ls="--")
    ax.set_yscale("symlog", linthresh=1e-2)
    ax.set(xlabel="v_min (km/s)", ylabel="slope (per km/s)", title="The slope an optimiser follows")
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[2]
    m = ax.pcolormesh(d["grid_vmin"], d["grid_vphot"], np.log10(d["syn_map"] + 1), cmap="Blues_r", shading="nearest")
    fig.colorbar(m, ax=ax, label="log10(chi-squared + 1)")
    rows = [json.loads(l) for l in (ROOT / "benchmarks/results.jsonl").read_text().splitlines()]
    rs = [r for r in rows if r.get("task") == "fit" and r["test"] == "si2_detached"]
    for r in rs:
        if r["code"] == "synjax" and (r.get("n_v", 100) != 100 or r.get("step", 5) != 5):
            continue
        color = SYN if r["code"] == "synapps" else JAX
        ax.annotate("", xy=(r["best"]["v_min"], r["best"]["v_phot"]), xytext=(r["x0"]["v_min"], r["x0"]["v_phot"]),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
    ax.plot(13000, 11000, "*", color="white", ms=14, mec=TEXT)
    ax.set(xlabel="v_min (km/s)", ylabel="v_phot (km/s)", title="SYN++ chi-squared; arrows: start to finish")
    ax.text(0.02, 0.02, "orange: SYNAPPS   blue: synjax   star: truth", transform=ax.transAxes, color=TEXT, fontsize=8)
    fig.savefig(PLOTS / "2_landscape.png")
    plt.close(fig)


def scaling():
    rs = load("synapps_scaling.json")
    if not rs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    n = np.array([r["n_free"] for r in rs])
    runs = np.array([r["runs"] for r in rs])
    axes[0].scatter(n, runs, s=60, color=SYN, edgecolor="white", linewidth=1.5, zorder=3, label="SYNAPPS, each start")
    ns = np.unique(n)
    med = [np.median(runs[n == k]) for k in ns]
    if len(ns) > 1:
        slope, icpt = np.polyfit(np.log(ns), np.log(med), 1)
        xx = np.linspace(ns.min(), max(ns.max(), 70), 50)
        axes[0].plot(xx, np.exp(icpt) * xx ** slope, color=SYN, lw=1, ls="--",
                     label=f"fit: runs ~ n^{slope:.1f}, {np.exp(icpt) * 65 ** slope:,.0f} at n = 65")
    axes[0].axhspan(19, 28, color=JAX, alpha=0.25, label="synjax L-BFGS, 5 free (measured)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set(xlabel="free parameters", ylabel="model runs to finish",
                title="SYNAPPS runs against number of free parameters")
    axes[0].legend(fontsize=8)
    worst = [max(abs(r["v_phot_err"]), max(map(abs, r["v_min_err"]))) for r in rs]
    axes[1].scatter(n, worst, s=60, color=SYN, edgecolor="white", linewidth=1.5, zorder=3)
    axes[1].set(xlabel="free parameters", ylabel="worst velocity error (km/s)",
                title="How far from the truth SYNAPPS stops")
    fig.savefig(PLOTS / "3_synapps_scaling.png")
    plt.close(fig)


def cost():
    rs = load("cost_accuracy.json")
    if not rs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    for r in rs:
        ax.scatter(r["fe_grad_s"], max(r["fe_shift"], 1e-5), s=70, color=JAX if r["source"] == "full" else AQUA,
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(r["name"], (r["fe_grad_s"], max(r["fe_shift"], 1e-5)), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=TEXT)
    ax.axhline(0.0151, color=SYN, lw=1, ls="--")
    ax.text(ax.get_xlim()[0], 0.0151, " synjax vs SYN++ today (Fe II, 0.015)", color=TEXT, fontsize=8, va="bottom")
    ax.set_yscale("log")
    ax.set(xlabel="Fe II gradient time, laptop CPU (s)", ylabel="max change in Fe II spectrum vs default",
           title="Cost against accuracy (default at 1e-5 = no change)")
    ax = axes[1]
    y = np.arange(len(rs))
    ax.barh(y + 0.2, [r["si_v_min_err"] for r in rs], height=0.38, color=JAX, label="v_min error")
    ax.barh(y - 0.2, [r["si_v_phot_err"] for r in rs], height=0.38, color=VIOLET, label="v_phot error")
    ax.set_yticks(y, [f"{r['name']}  ({r['si_fit_s']:.0f} s)" for r in rs], fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set(xlabel="error in fitted Si II parameter (km/s)", title="Si II fit to sharp-edged SYN++ (fit time)")
    ax.legend(fontsize=8)
    fig.savefig(PLOTS / "4_cost_accuracy.png")
    plt.close(fig)


def throughput():
    rs = load("throughput.json")
    if not rs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, code, name in [(axes[0], 1401, "Si II"), (axes[1], 2601, "Fe II")]:
        sub = [r for r in rs if r["ion"] == code]
        labels = [f"{r['mode']} x{r['n']}" for r in sub]
        vals = [r["per_min"] for r in sub]
        ax.bar(labels, vals, color=[GREY if r["mode"] == "single" else JAX for r in sub], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=TEXT)
        ax.set(ylabel="gradients per minute", title=f"{name}: filling the laptop's 10 cores")
    fig.savefig(PLOTS / "5_throughput.png")
    plt.close(fig)


def fisher():
    rs = load("fisher.json")
    if not rs:
        return
    fig, axes = plt.subplots(1, len(rs), figsize=(4 * len(rs), 3.8))
    for ax, r in zip(np.atleast_1d(axes), rs):
        c = np.array(r["corr"])
        ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
        k = len(r["free"])
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{c[i, j]:+.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(c[i, j]) > 0.6 else TEXT)
        names = [f"{f}\n+-{e:.2g}" for f, e in zip(r["free"], r["err"])]
        ax.set_xticks(range(k), r["free"], rotation=45, fontsize=7)
        ax.set_yticks(range(k), names, fontsize=7)
        ax.grid(False)
        ax.set_title(f"{r['ion']}, {r['shell']}", fontsize=10)
    fig.suptitle("Correlations and 1-sigma errors at 1% noise (Fisher matrix from synjax's derivatives)",
                 fontweight="bold")
    fig.savefig(PLOTS / "6_fisher.png")
    plt.close(fig)


def tuned():
    rs = load("synapps_tuned.json")
    if not rs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    modes = ["default", "restart", "fine"]
    colors = {"default": SYN, "restart": "#f2a600", "fine": VIOLET}
    for k, mode in enumerate(modes):
        sub = [r for r in rs if r["mode"] == mode]
        x = np.array([r["start"] for r in sub]) + (k - 1) * 0.25
        axes[0].bar(x, [abs(r["v_min_err"]) for r in sub], width=0.24, color=colors[mode], label=mode)
        axes[1].bar(x, [r["runs"] for r in sub], width=0.24, color=colors[mode], label=mode)
    axes[0].axhline(64, color=JAX, ls="--", lw=1.2, label="synjax, every start")
    axes[0].set(xlabel="start", ylabel="|v_min error| (km/s)", title="SYNAPPS settings: how close to the truth")
    axes[1].axhspan(19, 27, color=JAX, alpha=0.25, label="synjax gradients")
    axes[1].set(xlabel="start", ylabel="model runs", title="...and at what cost")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(PLOTS / "7_synapps_tuned.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in [race, landscape, scaling, cost, throughput, fisher, tuned]:
        try:
            f()
        except Exception as e:  # noqa: BLE001 (one bad plot should not stop the rest)
            print(f"{f.__name__}: {e}")
    print("plots in", PLOTS)
