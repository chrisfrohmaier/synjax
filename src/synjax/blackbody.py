"""Blackbody light from the photosphere (tutorial sections 2 and 5)."""
import jax.numpy as jnp

from .constants import HC_OVER_K


def planck(lam, T):
    """Blackbody intensity at wavelength lam (angstroms) and temperature T (K).

    Constant factors are dropped: synjax only ever uses ratios.
    """
    x = HC_OVER_K / (lam * T)
    return 1.0 / (lam**5 * jnp.expm1(x))


def shifted_planck(lam_obs, T, s):
    """Blackbody light sent at wavelength lam_obs * s in the source's frame, seen at lam_obs.

    s is the Doppler factor (source wavelength over observed wavelength). I_nu / nu^3
    is the same in every frame, which for intensity per unit wavelength reads
    I_obs(lam_obs) = I_src(lam_obs s) s^5.
    """
    return planck(lam_obs * s, T) * s**5
