"""Sobolev optical depths (tutorial 1 section 4; tutorial 2; tutorial 5).

SYN++ fixes one reference line per ion and scales the others by gf, wavelength
and a Boltzmann factor at the excitation temperature. Depth falls off
exponentially with speed between v_min and v_max; log_tau is the reference
line's depth at v_ref, one speed shared by every ion (as in SYN++). synjax swaps
SYN++'s hard velocity cutoffs for sigmoid edges of width `width` so gradients do
not vanish.

Lines live in an `Ion`: fixed-length arrays sorted blue to red, padded with
masked entries. One Ion can hold several ions (`combine_ions`): each line
carries the number of its ion, `species`, and the per-ion parameters (log_tau,
t_exc, v_min, v_max, v_e) become arrays with one entry per ion, in that order.
Build one with `make_ion`, or load real data with `synjax.atomic.load_ion` or
`load_ions`.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .constants import EDGE_WIDTH, K_EV, V_REF

ION_PARAMS = ("log_tau", "t_exc", "v_min", "v_max", "v_e")
sig = jax.nn.sigmoid


class Ion(NamedTuple):
    """Line data for one or more ions. A NamedTuple, so JAX treats it as a pytree
    of arrays.

    lam0, log_gf, e_low: line wavelength (angstroms), log10(gf) and lower-level
        energy (eV), each of shape (N,), sorted by wavelength.
    mask: 1.0 for real lines, 0.0 for padding.
    ref: reference lines, shape (K, 3), one row per ion: [wavelength, log10(gf),
        lower-level energy]. Ion k's reference line has optical depth
        10**log_tau[k] at v_ref. It need not be one of the lines (SYN++ takes it
        from refs.dat, in air, while its line lists are in vacuum).
    species: (N,) integer: which row of ref, and which entry of the per-ion
        parameters, each line belongs to. All 0 for a single ion.
    """
    lam0: jnp.ndarray
    log_gf: jnp.ndarray
    e_low: jnp.ndarray
    mask: jnp.ndarray
    ref: jnp.ndarray
    species: jnp.ndarray

    @property
    def n_ions(self):
        """Number of ions K (fixed when compiling, as it is an array shape)."""
        return self.ref.shape[0]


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
               ref=jnp.asarray(np.asarray(ref, dtype=float).reshape(-1, 3)),
               species=jnp.zeros(n_pad, dtype=int))


def combine_ions(ions, n_pad=None):
    """Merge several Ions into one, sorted blue to red. Ion k of the list becomes
    species k, so per-ion parameters must come in the same order. The same ion
    may appear twice (say, Ca II at high and low speed): its lines are then
    stored twice, once per species. Runs once at load time, in NumPy.
    """
    parts = [(np.asarray(i.lam0), np.asarray(i.log_gf), np.asarray(i.e_low),
              np.asarray(i.mask) > 0, np.asarray(i.ref).reshape(-1, 3)) for i in ions]
    if any(ref.shape[0] != 1 for *_, ref in parts):
        raise ValueError("combine_ions takes single ions")
    keep = lambda a, m: a[m]
    lam0 = np.concatenate([keep(l, m) for l, _, _, m, _ in parts])
    log_gf = np.concatenate([keep(g, m) for _, g, _, m, _ in parts])
    e_low = np.concatenate([keep(e, m) for _, _, e, m, _ in parts])
    species = np.concatenate([np.full(int(m.sum()), k) for k, (*_, m, _) in enumerate(parts)])
    order = np.argsort(lam0, kind="stable")
    n = len(lam0)
    n_pad = n if n_pad is None else n_pad
    if n_pad < n:
        raise ValueError(f"{n} lines do not fit in n_pad = {n_pad}")
    extra = n_pad - n
    pad = lambda a: np.concatenate([a[order], np.full(extra, a[order][-1])])
    return Ion(lam0=jnp.asarray(pad(lam0)), log_gf=jnp.asarray(pad(log_gf)),
               e_low=jnp.asarray(pad(e_low)),
               mask=jnp.asarray(np.concatenate([np.ones(n), np.zeros(extra)])),
               ref=jnp.asarray(np.concatenate([ref for *_, ref in parts])),
               species=jnp.asarray(pad(species)))


def per_ion(params, key):
    """A per-ion parameter as an array of shape (K,); a scalar counts as one ion."""
    return jnp.atleast_1d(params[key])


def relative_strength(ion, t_exc):
    """Optical depth of each line relative to its ion's reference line, at T_exc (K).

    tau_i / tau_ref = (g_i f_i / g_ref f_ref) (lam_i / lam_ref) exp(-(E_i - E_ref) / k T_exc)
    t_exc: scalar, or one per ion (K,). Padding gets zero.
    """
    ref = ion.ref[ion.species]
    t = jnp.atleast_1d(t_exc)[ion.species]
    ratio = (10**(ion.log_gf - ref[:, 1])
             * ion.lam0 / ref[:, 0]
             * jnp.exp(-(ion.e_low - ref[:, 2]) / (K_EV * t)))
    return ratio * ion.mask


def line_taus(params, ion):
    """Optical depth of every line at v_ref, split by ion: shape (N, K), with each
    line's depth in its own ion's column and zeros elsewhere."""
    tau = 10**per_ion(params, "log_tau")[ion.species] * relative_strength(ion, params["t_exc"])
    return tau[:, None] * (ion.species[:, None] == jnp.arange(ion.n_ions))


def tau_profile(v, params, width=EDGE_WIDTH, v_ref=V_REF):
    """Depth at speed v relative to depth at v_ref, for each ion: shape v.shape + (K,).

    Exponential fall-off exp((v_ref - v) / v_e), with soft edges at v_min and v_max.
    The exponent is capped at 700 so that it cannot overflow (which would turn
    inf * 0 into NaN where a sigmoid has rounded to zero); no physical depth comes
    near the cap.
    """
    v = jnp.asarray(v)[..., None]
    v_min, v_max, v_e = (per_ion(params, k) for k in ("v_min", "v_max", "v_e"))
    falloff = jnp.exp(jnp.minimum((v_ref - v) / v_e, 700.0))
    return falloff * sig((v - v_min) / width) * sig((v_max - v) / width)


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
