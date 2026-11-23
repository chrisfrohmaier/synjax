"""Compare SYN++ with synjax, both using SYN++'s atomic data.

Run SYN++ first (see README.md in this folder), then:
    python compare_synpp.py [test] [min_strength]
test is si2 (default) or fe2. synjax sums lines into 300 km/s bins, each placed
at the strength-weighted mean wavelength of its lines. Prints the largest
difference and the deepest absorption for each code, and saves
comparison_<test>.png. Other scripts here import its results with runpy.
"""
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from synjax import line_window, load_ion, make_bins, spectrum

HERE = Path(__file__).parent
TESTS = {"si2": (1401, "Si II"), "fe2": (2601, "Fe II")}
TEST = sys.argv[1] if len(sys.argv) > 1 else "si2"
MIN_STRENGTH = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
ION_CODE, ION_NAME = TESTS[TEST]
params = dict(log_tau=0.5, t_exc=10000., v_min=11000., v_max=30000.,
              v_e=2000., v_phot=11000., t_phot=12000.)

s = np.loadtxt(HERE / f"{TEST}.dat")
c = np.loadtxt(HERE / f"{TEST}_cont.dat")
w, syn = s[:, 0], s[:, 1] / c[:, 1]
ion = load_ion(ION_CODE, w.min(), w.max(), min_strength=MIN_STRENGTH)
bins = make_bins(ion, origin=line_window(w.min(), w.max())[0])
jx = np.asarray(spectrum(params, jnp.asarray(w), ion, bins=bins))
diff = jx - syn

print(f"{ion.lam0.shape[0]} {ION_NAME} lines in {bins.lam.shape[0]} bins (min_strength {MIN_STRENGTH:g})")
print(f"max |difference| {np.abs(diff).max():.4f} at {w[np.argmax(np.abs(diff))]:.0f} A, "
      f"rms {np.sqrt(np.mean(diff**2)):.4f}")
for name, arr in [("SYN++", syn), ("synjax", jx)]:
    i = np.argmin(arr)
    print(f"{name:>7}: deepest absorption {arr[i]:.3f} at {w[i]:.1f} A, peak {arr.max():.3f} at {w[np.argmax(arr)]:.1f} A")

fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), height_ratios=[3, 1])
a.plot(w, syn, label="SYN++")
a.plot(w, jx, "--", label="synjax")
a.set_ylabel("Normalised flux"); a.set_title(ION_NAME); a.legend()
b.plot(w, diff); b.axhline(0, color="grey", lw=0.5)
b.set_xlabel("Wavelength (A)"); b.set_ylabel("synjax - SYN++")
fig.savefig(HERE / f"comparison_{TEST}.png", dpi=150)
