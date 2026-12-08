"""Summing lines into wavelength bins, and scanning only nearby bins (tutorial 3).

An iron-group ion has ~10^5 lines. Stepping through each one, for every beam and
wavelength, costs too much. SYN++ instead sums line optical depths into narrow
log-wavelength bins (0.3 kkm/s wide) and steps through bins. We do the same:

- `make_bins` (load time, NumPy) gives each line a bin and keeps only bins that
  hold lines. With bin_width=None every line keeps its own bin (exact line mode).
- `binned_taus` (every run, JAX) sums each line's optical depth into its bin
  with segment_sum, one sum per ion (tutorial 5), and places each bin either at
  its centre (as SYN++ does) or at the strength-weighted mean wavelength of its
  lines (exact for a bin holding one line; moves smoothly with the parameters).

Light observed at lam can only meet lines with lam0 between lam (1 - v_outer/c)
and lam (1 + v_outer/c). make_bins counts the most bins any such window holds,
`window`, and the formal integral scans only that many bins per wavelength.
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .constants import C, EDGE_WIDTH, V_REF
from .opacity import per_ion, relative_strength

C_SYNPP = 299792.0  # km/s; SYN++'s value, so bin edges fall where SYN++'s do


@dataclass(frozen=True)
class Bins:
    """Bins for one Ion. Arrays are traced by JAX; the other fields are fixed
    (static) so that array shapes are known when compiling.

    lam: (B,) bin centre wavelengths (angstroms), blue to red.
    index: (N,) the bin of each line of the Ion.
    window: number of bins scanned per wavelength.
    source_window: number of bluer bins that can reach each bin in the source
        function (tutorial 4).
    v_outer: speed (km/s) the windows were sized for.
    width: bin width (km/s), or 0.0 for one bin per line.
    position: "weighted" or "centre".
    """
    lam: jnp.ndarray
    index: jnp.ndarray
    window: int
    source_window: int
    v_outer: float
    width: float
    position: str


jax.tree_util.register_dataclass(Bins, data_fields=["lam", "index"],
                                 meta_fields=["window", "source_window", "v_outer", "width",
                                              "position"])


def make_bins(ion, bin_width=300.0, v_outer=40000.0, origin=None, position="weighted"):
    """Assign each line of `ion` to a log-wavelength bin of width bin_width (km/s).

    origin: wavelength of the first bin edge. To match SYN++'s bins exactly, pass
        line_window(lam_min, lam_max, v_outer)[0], as SYN++ does; by default the
        bluest line.
    bin_width=None: one bin per line (no merging), still with a window.
    position: "weighted" (strength-weighted mean wavelength of each bin's lines)
        or "centre" (bin centre, as SYN++).
    """
    if position not in ("weighted", "centre"):
        raise ValueError("position must be 'weighted' or 'centre'")
    lam = np.asarray(ion.lam0, dtype=float)
    if bin_width is None or bin_width == 0:
        centres, index, width = lam.copy(), np.arange(len(lam)), 0.0
    else:
        factor = 1.0 + bin_width / C_SYNPP
        origin = lam.min() if origin is None else origin
        if lam.min() < origin:
            raise ValueError("origin must lie blue of every line")
        k = np.floor(np.log(lam / origin) / np.log(factor)).astype(np.int64)
        occupied, index = np.unique(k, return_inverse=True)
        centres = origin * factor**occupied * 0.5 * (1.0 + factor)
        width = float(bin_width)

    # The most bins any window lam0 in [lam (1 - b), lam (1 + b)] can hold, plus one
    # bin of slack each side for weighted positions.
    b = v_outer / C
    ends = np.searchsorted(centres, centres * (1 + b) / (1 - b), side="right")
    window = int(min(len(centres), (ends - np.arange(len(centres))).max() + 2))
    # In the source function, bin j sees bluer bins lam_i > lam_j / (1 + 2 b), as no
    # ray is longer than 2 v_outer; again one bin of slack.
    starts = np.searchsorted(centres, centres / (1 + 2 * b), side="left")
    source_window = int(max(1, min(len(centres), (np.arange(len(centres)) - starts).max() + 1)))
    return Bins(lam=jnp.asarray(centres), index=jnp.asarray(index), window=window,
                source_window=source_window, v_outer=float(v_outer), width=width,
                position=position)


def peak_depth(params, width=EDGE_WIDTH, v_ref=V_REF):
    """Each ion's depth, relative to 10**log_tau, where it is deepest in sight: at
    v_min, or at the photosphere if v_min lies inside it. A smooth maximum of the
    two (softplus, over `width` km/s) keeps gradients smooth. Shape (K,), scaled so
    the largest is 1: only ratios between ions matter, and the scaling stops
    overflow when v_e is small."""
    v_min, v_e = per_ion(params, "v_min"), per_ion(params, "v_e")
    inner = params["v_phot"] + width * jax.nn.softplus((v_min - params["v_phot"]) / width)
    log_depth = (v_ref - inner) / v_e
    return jnp.exp(log_depth - jax.lax.stop_gradient(jnp.max(log_depth)))


def binned_taus(params, ion, bins, width=EDGE_WIDTH, v_ref=V_REF):
    """Each bin's wavelength (B,), and its optical depth at v_ref for each ion (B, K).

    Lines of different ions in one bin share the bin's position but keep separate
    depths, so each ion keeps its own fall-off with speed. With
    position="weighted", each line's weight is its depth at v_ref times its ion's
    peak_depth: lines of one ion weigh by strength, as for a single ion, and an
    ion whose gas starts far out (or falls off fast) counts for what it shows.
    """
    n_bins, n_ions = bins.lam.shape[0], ion.n_ions
    tau_line = 10**per_ion(params, "log_tau")[ion.species] * relative_strength(ion, params["t_exc"])
    tau = jax.ops.segment_sum(tau_line, bins.index * n_ions + ion.species, n_bins * n_ions)
    tau = tau.reshape(n_bins, n_ions)
    if bins.position == "centre":
        return bins.lam, tau
    weight = tau_line * peak_depth(params, width, v_ref)[ion.species]
    # Weights can span many powers of ten across ions; scale them so the largest is 1.
    weight = weight / jax.lax.stop_gradient(jnp.max(weight))
    total = jax.ops.segment_sum(weight, bins.index, n_bins)
    mean = jax.ops.segment_sum(weight * ion.lam0, bins.index, n_bins) / jnp.where(total > 0, total, 1.0)
    return jnp.where(total > 0, mean, bins.lam), tau


def window_start(bins, lam_obs):
    """Index of the first bin scanned for light observed at lam_obs."""
    n_bins = bins.lam.shape[0]
    blue = lam_obs * (1.0 - bins.v_outer / C) * (1.0 - bins.width / C)  # one bin of slack
    return jnp.clip(jnp.searchsorted(bins.lam, blue), 0, n_bins - bins.window)
