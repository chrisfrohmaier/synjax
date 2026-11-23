"""Where lines act, and how bright the photosphere looks (tutorial sections 3 and 5).

Speeds along the line of sight, z, are positive towards the observer.
"""
import jax.numpy as jnp

from .constants import C


def doppler_factor(z):
    """Wavelength in the gas's frame divided by the wavelength we observe,
    for gas moving towards us at z (km/s).

    First order in v/c, as in SYN++: lam_gas = lam_obs (1 + z/c).
    """
    return 1.0 + z / C


def resonance_point(lam_obs, lam0, p):
    """Sobolev resonance point of line lam0 for light observed at lam_obs,
    on a beam with impact parameter p (km/s).

    Inverts doppler_factor: z = c (lam0 / lam_obs - 1). This is SYN++'s convention;
    the other first-order form, z = c (1 - lam_obs / lam0), gives speeds about
    (1 - v/c) times smaller (roughly 400 km/s at 12,000 km/s).
    Returns z (km/s) and the gas speed v.
    """
    z = C * (lam0 / lam_obs - 1.0)
    v = jnp.sqrt(p**2 + z**2)
    return z, v


def dilution(v, v_phot):
    """Dilution factor W: fraction of the sky covered by the photosphere, seen from v.

    The floor on v and the clip keep the square root safe for gradients.
    """
    ratio = v_phot / jnp.maximum(v, v_phot * 1.0001)
    return 0.5 * (1.0 - jnp.sqrt(jnp.clip(1.0 - ratio**2, 1e-12)))
