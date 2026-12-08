"""Compare SYN++ with synjax, both using SYN++'s atomic data.

Run SYN++ first (see README.md in this folder), then:
    python compare_synpp.py [test] [cut]
test (default si2):
    si2, fe2               one ion, shell from the photosphere (11,000 km/s)
    si2_detached, fe2_detached
                           shell from 13,000 km/s, above the photosphere
    si2_detached_fine, fe2_detached_fine
                           the same, with SYN++ on a 10 km/s radial grid (its
                           default 293 km/s grid smears the v_min cut)
    demo_flat              twelve ions (ES's Type Ia demo), flattened
    demo_warp              the same, unflattened: SYN++'s units and the warping polynomial
cut: for one ion, min_strength (default 1e-4); for several, tau_min (default
1e-4): each ion keeps the lines that can reach depth tau_min at v_ref.

Every parameter and setting comes from the test's SYN++ control file
(<test>.yaml, or si2_test.yaml and fe2_test.yaml). synjax sums lines into 300 km/s bins, each placed at the
strength-weighted mean wavelength of its lines. Prints the largest difference
and the deepest absorption for each code, and saves comparison_<test>.png.
Other scripts here import its results with runpy: w, syn, jx, ion, bins,
params (per-ion entries as scalars for one ion) and kw (settings for spectrum).
"""
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib
import numpy as np
import yaml

from synjax import line_window, load_ion, load_ions, make_bins, spectrum

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
# test: (title, continuum run or None). The single-ion runs use flatten: No and are
# divided by a run with the ion switched off; the detached tests share those.
TESTS = {"si2": ("Si II", "si2"), "fe2": ("Fe II", "fe2"),
         "si2_detached": ("Si II, detached", "si2"),
         "fe2_detached": ("Fe II, detached", "fe2"),
         "si2_detached_fine": ("Si II, detached, fine SYN++ grid", "si2"),
         "fe2_detached_fine": ("Fe II, detached, fine SYN++ grid", "fe2"),
         "demo_flat": ("ES Type Ia demo, 12 ions, flattened", None),
         "demo_warp": ("ES Type Ia demo, 12 ions, SYN++ units and warp", None)}
TEST = sys.argv[1] if len(sys.argv) > 1 else "si2"
CUT = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
TITLE, CONT = TESTS[TEST]


def read_control(path):
    """synjax parameters and spectrum settings from a SYN++ control file (one setup;
    SYN++ units, 1000 km/s and 1000 K, converted to km/s and K)."""
    c = yaml.safe_load(open(path))
    s = c["setups"][0]
    if not all(s["active"]):
        raise ValueError("inactive ions are not supported here")
    ions = [int(i) for i in s["ions"]]
    per_ion = lambda key, scale=1.0: np.asarray(s[key], dtype=float) * scale
    params = dict(log_tau=per_ion("log_tau"), t_exc=per_ion("temp", 1e3),
                  v_min=per_ion("v_min", 1e3), v_max=per_ion("v_max", 1e3),
                  v_e=per_ion("aux", 1e3), v_phot=1e3 * s["v_phot"], t_phot=1e3 * s["t_phot"],
                  a0=float(s["a0"]), a1=float(s["a1"]), a2=float(s["a2"]))
    if len(ions) == 1:
        params.update({k: float(params[k][0]) for k in ("log_tau", "t_exc", "v_min", "v_max", "v_e")})
    kw = dict(v_ref=1e3 * c["opacity"]["v_ref"], v_outer=1e3 * s["v_outer"],
              flatten=bool(c["spectrum"]["flatten"]))
    return ions, params, kw, 1e3 * c["grid"]["v_outer_max"]


CONTROL = {"si2": "si2_test", "fe2": "fe2_test"}.get(TEST, TEST)  # older names
ions, params, kw, v_outer_max = read_control(HERE / f"{CONTROL}.yaml")
s = np.loadtxt(HERE / f"{TEST}.dat")
w, syn = s[:, 0], s[:, 1]
if CONT is not None:  # divide by the continuum run, and flatten synjax to match
    syn = syn / np.loadtxt(HERE / f"{CONT}_cont.dat")[:, 1]
    kw["flatten"] = True

if len(ions) == 1:
    ion = load_ion(ions[0], w.min(), w.max(), v_outer=v_outer_max, min_strength=CUT)
    cut_note = f"min_strength {CUT:g}"
else:
    cuts = np.minimum(1e-4, CUT / 10**params["log_tau"])
    ion = load_ions(ions, w.min(), w.max(), v_outer=v_outer_max, min_strength=cuts)
    cut_note = f"tau_min {CUT:g} at v_ref"
bins = make_bins(ion, v_outer=v_outer_max, origin=line_window(w.min(), w.max(), v_outer_max)[0])
jx = np.asarray(spectrum(params, jnp.asarray(w), ion, bins=bins, **kw))

# Unflattened spectra are compared relative to SYN++'s flux.
diff = jx - syn if kw["flatten"] else jx / syn - 1.0
what = "difference" if kw["flatten"] else "relative difference"
print(f"{ion.lam0.shape[0]} lines of {len(ions)} ion(s) in {bins.lam.shape[0]} bins ({cut_note})")
print(f"max |{what}| {np.abs(diff).max():.4f} at {w[np.argmax(np.abs(diff))]:.0f} A, "
      f"rms {np.sqrt(np.mean(diff**2)):.4f}")
for name, arr in [("SYN++", syn), ("synjax", jx)]:
    i = np.argmin(arr)
    print(f"{name:>7}: deepest absorption {arr[i]:.3f} at {w[i]:.1f} A, peak {arr.max():.3f} at {w[np.argmax(arr)]:.1f} A")

fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), height_ratios=[3, 1])
a.plot(w, syn, label="SYN++")
a.plot(w, jx, "--", label="synjax")
a.set_ylabel("Normalised flux" if kw["flatten"] else "Flux (SYN++ units)")
a.set_title(TITLE); a.legend()
b.plot(w, diff); b.axhline(0, color="grey", lw=0.5)
b.set_xlabel("Wavelength (A)"); b.set_ylabel("synjax - SYN++" if kw["flatten"] else "synjax / SYN++ - 1")
fig.savefig(HERE / f"comparison_{TEST}.png", dpi=150)
