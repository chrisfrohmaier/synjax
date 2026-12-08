"""Split the synjax - SYN++ difference into its causes (Si II test).

Starts from synjax's original physics and adds SYN++'s features one at a time, using the NumPy
port in synpp_port.py (which matches SYN++ to 4e-5). Needs si2.dat, si2_cont.dat
and astropy.
    python decompose_synpp.py
Writes decomposition.png.
"""
import runpy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from synpp_port import run  # noqa: E402
from synjax import EDGE_WIDTH, relative_strength  # noqa: E402

sys.argv = sys.argv[:1]
g = runpy.run_path(str(HERE / "compare_synpp.py"))
w, syn, jx, ion = g["w"], g["syn"], g["jx"], g["ion"]
real = np.asarray(ion.mask) > 0
wl = np.asarray(ion.lam0)[real]
strength = np.asarray(relative_strength(ion, 10000.0))[real]
o = np.argsort(wl)
P = dict(log_tau=0.5, v_min=11., v_max=30., aux=2., v_phot=11., t_phot=12., v_ref=11.)

steps = [
    ("old synjax physics (sharp limb)", dict(doppler="synjax", source="W_obs", phot_shift=False, cube=False)),
    ("+ SYN++ wavelength-to-speed mapping", dict(doppler="synpp", source="W", phot_shift=False, cube=False)),
    ("+ Doppler-shifted light (= synjax now)", dict(source="W")),
    ("+ angle-integrated source function", dict(source="J")),
    ("+ line overlap (= SYN++)", dict(source="full")),
]
fig, ax = plt.subplots(figsize=(9, 5))
print(f"{'step':45s} {'max':>7s} {'rms':>7s}")
for name, kw in steps:
    d = run(wl[o], strength[o], w, **P, **kw) - syn
    print(f"{name:45s} {np.abs(d).max():7.4f} {np.sqrt(np.mean(d**2)):7.4f}")
    ax.plot(w, d, label=name)
d = jx - syn
print(f"{'synjax library (binned; soft edges ' + format(EDGE_WIDTH, 'g') + ' km/s)':45s} {np.abs(d).max():7.4f} {np.sqrt(np.mean(d**2)):7.4f}")
ax.plot(w, d, "k:", label="synjax library")
ax.axhline(0, color="grey", lw=0.5)
ax.set_xlabel("Wavelength (A)"); ax.set_ylabel("model - SYN++")
ax.legend(fontsize=8)
fig.savefig(HERE / "decomposition.png", dpi=150)
