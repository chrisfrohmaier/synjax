"""What does the fit look like to an optimiser? Chi-squared against v_min and v_phot.

For the detached Si II test (SYN++ default grid) this scans chi-squared:
  - along v_min with SYN++ and with synjax (and synjax's gradient d chi2 / d v_min),
  - over a v_min x v_phot grid with SYN++,
holding the other parameters at the truth. Errors are 1% of the continuum, as in
fit_race.py. Writes benchmarks/plots/landscape.npz; plot with plot_studies.py.
"""
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from synjax import line_window, load_ion, make_bins, spectrum

ROOT = Path(__file__).resolve().parents[2]
VALID = ROOT / "validation/synpp"
SYNPP = str(Path.home() / "local/bin/syn++")
OUT = ROOT / "benchmarks/plots/landscape.npz"
TMP = ROOT / "benchmarks/runs/landscape"
TRUTH = dict(log_tau=0.5, t_exc=10000., v_min=13000., v_max=30000., v_e=2000., v_phot=11000., t_phot=12000.)

target = np.loadtxt(VALID / "si2_detached.dat")
cont = np.loadtxt(VALID / "si2_cont.dat")[:, 1]
w, flux = target[:, 0], target[:, 1]
sigma = 0.01 * cont


def synpp_chi2(points):
    """chi-squared of SYN++ against the target for each (v_min, v_phot) in km/s."""
    text = (VALID / "si2_detached.yaml").read_text()
    head, setup = text.split("setups:\n")
    setups = ""
    for v_min, v_phot in points:
        setups += (setup.replace("v_min:  [13.0]", f"v_min:  [{v_min / 1000:.4f}]")
                        .replace("v_phot: 11.0", f"v_phot: {v_phot / 1000:.4f}"))
    TMP.mkdir(parents=True, exist_ok=True)
    (TMP / "scan.yaml").write_text(head + "setups:\n" + setups)
    out = subprocess.run([SYNPP, str(TMP / "scan.yaml")], capture_output=True, text=True, check=True).stdout
    blocks = [b for b in out.strip().split("\n\n") if b.strip()]
    assert len(blocks) == len(points), (len(blocks), len(points))
    return np.array([np.sum(((np.loadtxt(b.splitlines())[:, 1] - flux) / sigma) ** 2) for b in blocks])


ion = load_ion(1401, w.min(), w.max())
bins = make_bins(ion, origin=line_window(w.min(), w.max())[0])
W, Y = jnp.asarray(w), jnp.asarray(flux / cont)


def synjax_chi2(v_min, v_phot=11000.):
    p = dict(TRUTH, v_min=v_min, v_phot=v_phot)
    return jnp.sum(((spectrum(p, W, ion, bins=bins, v_ref=13000.)  # as the SYN++ files - Y) / 0.01) ** 2)


v_min = np.arange(12000., 14001., 10.)
print("SYN++ along v_min ...", flush=True)
syn_line = synpp_chi2([(v, 11000.) for v in v_min])
print("synjax along v_min ...", flush=True)
f = jax.jit(jax.value_and_grad(synjax_chi2))
jx = [f(jnp.asarray(v)) for v in v_min]
jx_line = np.array([float(a) for a, _ in jx])
jx_grad = np.array([float(g) for _, g in jx])

print("SYN++ over v_min x v_phot ...", flush=True)
grid_vmin = np.arange(12000., 14001., 50.)
grid_vphot = np.arange(10000., 12001., 50.)
pts = [(a, b) for b in grid_vphot for a in grid_vmin]
syn_map = synpp_chi2(pts).reshape(len(grid_vphot), len(grid_vmin))

np.savez(OUT, v_min=v_min, syn_line=syn_line, jx_line=jx_line, jx_grad=jx_grad,
         grid_vmin=grid_vmin, grid_vphot=grid_vphot, syn_map=syn_map)
flat = np.mean(np.diff(syn_line) == 0)
print(f"SYN++: chi2 unchanged between neighbouring v_min points (10 km/s apart) {100 * flat:.0f}% of the time")
print(f"synjax: minimum at v_min = {v_min[np.argmin(jx_line)]:.0f} km/s; SYN++ minimum plateau "
      f"{v_min[syn_line == syn_line.min()].min():.0f} to {v_min[syn_line == syn_line.min()].max():.0f} km/s")
