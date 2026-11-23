"""Compare SYN++ with synjax run on SYN++'s own Si II line list.

This separates the radiative transfer from the atomic data: any difference
left over comes from the model, not the lines. Needs astropy, si2.dat and
si2_cont.dat (see README.md in this folder).
    python compare_synpp_linelist.py [/path/to/es/lines]
"""
import sys
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits

from synjax import spectrum

HERE = Path(__file__).parent
LINE_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "local/share/es/lines")
REF = (6347.1088867, 1.9815270, 8.1312284)  # Si II in refs.dat: air wavelength, gf, E (eV)
T_EXC = 10000.0


def read_es_lines(path):
    """Unpack an ES line file, as ES_LineManager.cc does. Returns wavelength (A), gf, E (eV)."""
    b = fits.open(path)[1].data["basic"].astype(np.int64)
    step = 0.001 * np.log(10)
    hc_ev = 6.62619e-27 * 2.997924562e10 / 1.602e-12
    wl = 10 * np.exp((b & 0xFFFFFFFF) * np.log(1 + 1 / 2e6))
    gf = np.exp(step * (((b >> 48) & 0xFFFF).astype(np.int16) - 16384))
    el = np.exp(step * (((b >> 32) & 0xFFFF).astype(np.int16) - 16384)) * hc_ev
    return wl, gf, el


wl, gf, el = read_es_lines(LINE_DIR / "line.kurucz.1401.fits")
strength = wl * gf * np.exp(11604.506 * (REF[2] - el) / T_EXC) / REF[0] / REF[1]
keep = (wl > 3000) & (wl < 8500) & (strength > 1e-4)
lines = jnp.array(np.c_[wl[keep], np.log10(gf[keep]), el[keep]])
ref = int(np.argmax(strength[keep]))  # 6348.86 (vacuum); SYN++ scales from the air 6347.11 in refs.dat
print(f"{keep.sum()} lines; reference {float(lines[ref, 0]):.2f} A")

params = dict(log_tau=0.5 + np.log10(strength[keep][ref]), t_exc=T_EXC, v_min=11000., v_max=30000.,
              v_e=2000., v_phot=11000., t_phot=12000.)
s = np.loadtxt(HERE / "si2.dat")
c = np.loadtxt(HERE / "si2_cont.dat")
w, syn = s[:, 0], s[:, 1] / c[:, 1]
jx = np.asarray(spectrum(params, jnp.asarray(w), lines, ref=ref))
diff = jx - syn
print(f"max |difference| {np.abs(diff).max():.4f} at {w[np.argmax(np.abs(diff))]:.0f} A, "
      f"rms {np.sqrt(np.mean(diff**2)):.4f}")

fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(9, 6), height_ratios=[3, 1])
a.plot(w, syn, label="SYN++")
a.plot(w, jx, "--", label="synjax, SYN++ line list")
a.set_ylabel("Normalised flux"); a.legend()
b.plot(w, diff); b.axhline(0, color="grey", lw=0.5)
b.set_xlabel("Wavelength (A)"); b.set_ylabel("synjax - SYN++")
fig.savefig(HERE / "comparison_linelist.png", dpi=150)
