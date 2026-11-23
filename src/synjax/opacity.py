"""Sobolev optical depths (tutorial section 4).

SYN++ fixes one reference line per ion and scales the others by gf, wavelength
and a Boltzmann factor at the excitation temperature. Depth falls off
exponentially with speed between v_min and v_max. synjax swaps SYN++'s hard
velocity cutoffs for sigmoid edges of width `width` so gradients do not vanish.
"""
import jax
import jax.numpy as jnp

from .constants import K_EV

sig = jax.nn.sigmoid

# Si II lines: wavelength (angstroms), log10(gf), lower-level energy (eV).
# PLACEHOLDER VALUES for development and teaching. Replace with Kurucz/NIST
# data (and match the SYN++ line list) before any science use.
SI2 = jnp.array([
    [3856.02, -0.406,  6.859], [3862.60, -0.757,  6.857],
    [4128.05,  0.359,  9.837], [4130.89,  0.552,  9.839],
    [5957.56, -0.225, 10.067], [5978.93,  0.084, 10.074],
    [6347.11,  0.149,  8.121], [6371.37, -0.082,  8.121],
])
SI2_REF = 6  # reference line: Si II 6347 (blue line of the 6355 doublet)


def line_taus(params, lines, ref=SI2_REF):
    """Optical depth of every line at v_min, scaled from the reference line.

    tau_i / tau_ref = (g_i f_i / g_ref f_ref) (lam_i / lam_ref) exp(-(E_i - E_ref) / k T_exc)
    """
    lam0, log_gf, E = lines.T
    ratio = (10**(log_gf - log_gf[ref])
             * lam0 / lam0[ref]
             * jnp.exp(-(E - E[ref]) / (K_EV * params["t_exc"])))
    return 10**params["log_tau"] * ratio


def tau_profile(v, params, width=200.0):
    """Exponential fall-off with speed, with soft edges at v_min and v_max."""
    falloff = jnp.exp((params["v_min"] - v) / params["v_e"])
    edges = sig((v - params["v_min"]) / width) * sig((params["v_max"] - v) / width)
    return falloff * edges
