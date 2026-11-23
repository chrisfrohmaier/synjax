"""Compare SYN++ output with synjax for the Si II test case.

Run SYN++ first (see README.md in this folder), then:
    python compare_synpp.py
Assumes SYN++ writes wavelength and flux as its first two columns.
"""
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from synjax import SI2, spectrum

HERE = Path(__file__).parent
PARAMS = dict(log_tau=0.5, t_exc=10000., v_min=11000., v_max=30000.,
              v_e=2000., v_phot=11000., t_phot=12000.)

s = np.loadtxt(HERE / "si2.dat")
c = np.loadtxt(HERE / "si2_cont.dat")
w = s[:, 0]
syn = s[:, 1] / c[:, 1]
jx = np.asarray(spectrum(PARAMS, jnp.asarray(w), SI2))

diff = jx - syn
print(f"max |difference|: {np.abs(diff).max():.4f}")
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
plt.show()
