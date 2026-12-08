"""Is the loss smooth in v_min at a given soft-edge width? (Si II, detached shell.)

Scans v_min across 12,880 to 13,120 km/s in 4 km/s steps, fitting nothing, and
reports how much the gradient wiggles about a smooth trend. Narrow edges let the
beam spacing show through as bumps in the gradient, which upset NUTS.
    python edge_smoothness.py [width ...]      # default 200 50 25 10
Needs si2_detached_fine.dat and si2_cont.dat. Writes edge_smoothness.png.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from synjax import line_window, load_ion, make_bins, spectrum

HERE = Path(__file__).parent
WIDTHS = [float(a) for a in sys.argv[1:]] or [200.0, 50.0, 25.0, 10.0]
s, c = np.loadtxt(HERE / "si2_detached_fine.dat"), np.loadtxt(HERE / "si2_cont.dat")
w, syn = s[:, 0], s[:, 1] / c[:, 1]
P0 = dict(log_tau=0.5, t_exc=10000., v_min=13000., v_max=30000., v_e=2000., v_phot=11000., t_phot=12000.)
ion = load_ion(1401, w.min(), w.max())
bins = make_bins(ion, origin=line_window(w.min(), w.max())[0])
W, Y = jnp.asarray(w), jnp.asarray(syn)
vms = np.arange(12880.0, 13120.1, 4.0)

fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
for width in WIDTHS:
    loss = lambda vm: jnp.sum((spectrum({**P0, "v_min": vm}, W, ion, bins=bins, width=width, v_ref=13000.) - Y) ** 2)
    vg = jax.jit(jax.value_and_grad(loss))
    out = [vg(vm) for vm in vms]
    L = np.array([float(a) for a, _ in out])
    G = np.array([float(b) for _, b in out])
    wiggle = np.std(G - np.polyval(np.polyfit(vms, G, 3), vms)) / np.std(G)
    print(f"width {width:5.0f} km/s: gradient wiggles by {100 * wiggle:.1f}% of its spread; "
          f"loss is least at v_min = {vms[np.argmin(L)]:.0f} km/s")
    top.plot(vms, L, label=f"{width:g} km/s")
    bottom.plot(vms, G / np.abs(G).max(), label=f"{width:g} km/s")
top.set_ylabel("loss"); top.legend()
bottom.set_ylabel("d loss / d v_min (scaled)"); bottom.set_xlabel("v_min (km/s)")
bottom.axhline(0, color="grey", lw=0.5)
fig.savefig(HERE / "edge_smoothness.png", dpi=110)
