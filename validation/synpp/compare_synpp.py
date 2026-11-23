"""Compare SYN++ with synjax for the Si II test, both using SYN++'s atomic data.

Run SYN++ first (see README.md in this folder), then:
    python compare_synpp.py [min_strength]
Prints the largest difference and the Si II minimum and peak for each code, and
saves comparison.png. Other scripts here import its results with runpy.
"""
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from synjax import load_ion, spectrum

HERE = Path(__file__).parent
MIN_STRENGTH = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-4
params = dict(log_tau=0.5, t_exc=10000., v_min=11000., v_max=30000.,
              v_e=2000., v_phot=11000., t_phot=12000.)

s = np.loadtxt(HERE / "si2.dat")
c = np.loadtxt(HERE / "si2_cont.dat")
w, syn = s[:, 0], s[:, 1] / c[:, 1]
ion = load_ion(1401, w.min(), w.max(), min_strength=MIN_STRENGTH)
jx = np.asarray(spectrum(params, jnp.asarray(w), ion))
diff = jx - syn

print(f"{ion.lam0.shape[0]} Si II lines (min_strength {MIN_STRENGTH:g})")
print(f"max |difference| {np.abs(diff).max():.4f} at {w[np.argmax(np.abs(diff))]:.0f} A, "
      f"rms {np.sqrt(np.mean(diff**2)):.4f}")
for name, arr in [("SYN++", syn), ("synjax", jx)]:
    win = (w > 6000) & (w < 6500)
    i = np.argmin(np.where(win, arr, 9))
    print(f"{name:>7}: Si II minimum {arr[i]:.3f} at {w[i]:.1f} A, peak {arr.max():.3f} at {w[np.argmax(arr)]:.1f} A")

fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), height_ratios=[3, 1])
a.plot(w, syn, label="SYN++")
a.plot(w, jx, "--", label="synjax")
a.set_ylabel("Normalised flux"); a.legend()
b.plot(w, diff); b.axhline(0, color="grey", lw=0.5)
b.set_xlabel("Wavelength (A)"); b.set_ylabel("synjax - SYN++")
fig.savefig(HERE / "comparison.png", dpi=150)
