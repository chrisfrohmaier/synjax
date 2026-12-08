"""Sobolev optical depths (tutorial 1 section 4; tutorial 2).

SYN++ fixes one reference line per ion and scales the others by gf, wavelength
and a Boltzmann factor at the excitation temperature. Depth falls off
exponentially with speed between v_min and v_max. synjax swaps SYN++'s hard
velocity cutoffs for sigmoid edges of width `width` so gradients do not vanish.

An ion's lines live in an `Ion`: fixed-length arrays sorted blue to red, padded
with masked entries so that several ions (or the same ion over different
wavelength ranges) can share one array shape. Build one with `make_ion`, or load
real data with `synjax.atomic.load_ion`.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .constants import EDGE_WIDTH, K_EV

sig = jax.nn.sigmoid


class Ion(NamedTuple):
    """Line data for one ion. A NamedTuple, so JAX treats it as a pytree of arrays.

    lam0, log_gf, e_low: line wavelength (angstroms), log10(gf) and lower-level
        energy (eV), each of shape (N,), sorted by wavelength.
    mask: 1.0 for real lines, 0.0 for padding.
    ref: reference line as [wavelength, log10(gf), lower-level energy]. Its
        optical depth is 10**log_tau. It need not be one of the lines (SYN++
        takes it from refs.dat, in air, while its line lists are in vacuum).
    """
    lam0: jnp.ndarray
    log_gf: jnp.ndarray
    e_low: jnp.ndarray
    mask: jnp.ndarray
    ref: jnp.ndarray


def make_ion(lam0, log_gf, e_low, ref, n_pad=None):
    """Build an Ion from line arrays: sort blue to red, then pad to n_pad lines.

    Padding repeats the reddest line (keeping the order) with mask 0, so it adds
    no optical depth. Runs once at load time, in NumPy.
    """
    lam0, log_gf, e_low = (np.asarray(a, dtype=float) for a in (lam0, log_gf, e_low))
    order = np.argsort(lam0)
    lam0, log_gf, e_low = lam0[order], log_gf[order], e_low[order]
    n = len(lam0)
    n_pad = n if n_pad is None else n_pad
    if n_pad < n:
        raise ValueError(f"{n} lines do not fit in n_pad = {n_pad}")
    extra = n_pad - n
    pad = lambda a, value: np.concatenate([a, np.full(extra, value)])
    return Ion(lam0=jnp.asarray(pad(lam0, lam0[-1])),
               log_gf=jnp.asarray(pad(log_gf, log_gf[-1])),
               e_low=jnp.asarray(pad(e_low, e_low[-1])),
               mask=jnp.asarray(pad(np.ones(n), 0.0)),
               ref=jnp.asarray(np.asarray(ref, dtype=float)))


def relative_strength(ion, t_exc):
    """Optical depth of each line relative to the reference line, at T_exc (K).

    tau_i / tau_ref = (g_i f_i / g_ref f_ref) (lam_i / lam_ref) exp(-(E_i - E_ref) / k T_exc)
    Padding gets zero.
    """
    lam_ref, log_gf_ref, e_ref = ion.ref
    ratio = (10**(ion.log_gf - log_gf_ref)
             * ion.lam0 / lam_ref
             * jnp.exp(-(ion.e_low - e_ref) / (K_EV * t_exc)))
    return ratio * ion.mask


def line_taus(params, ion):
    """Optical depth of every line at v_min."""
    return 10**params["log_tau"] * relative_strength(ion, params["t_exc"])


def tau_profile(v, params, width=EDGE_WIDTH):
    """Exponential fall-off with speed, with soft edges at v_min and v_max."""
    falloff = jnp.exp((params["v_min"] - v) / params["v_e"])
    edges = sig((v - params["v_min"]) / width) * sig((params["v_max"] - v) / width)
    return falloff * edges


# Si II lines: wavelength (angstroms), log10(gf), lower-level energy (eV).
# PLACEHOLDER VALUES for tests and tutorial 1 only; the strengths are wrong and
# Si II 5041/5056 are missing. For science use synjax.atomic.load_ion(1401, ...).
_SI2_TABLE = np.array([
    [3856.02, -0.406,  6.859], [3862.60, -0.757,  6.857],
    [4128.05,  0.359,  9.837], [4130.89,  0.552,  9.839],
    [5957.56, -0.225, 10.067], [5978.93,  0.084, 10.074],
    [6347.11,  0.149,  8.121], [6371.37, -0.082,  8.121],
])
SI2_PLACEHOLDER = make_ion(*_SI2_TABLE.T, ref=_SI2_TABLE[6])  # reference: Si II 6347
