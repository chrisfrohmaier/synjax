"""Fitting (tutorial section 9). Stub: the NumPyro model comes later.

Planned: warping polynomial, Gaussian likelihood with observed errors, priors
on every parameter, NUTS sampling, host-galaxy component (see docs/PLAN.md).
"""
import jax.numpy as jnp

from .transfer import spectrum


def sse_loss(params, lam, ion, flux_obs, **kwargs):
    """Sum of squared differences between model and observed flux."""
    return jnp.sum((spectrum(params, lam, ion, **kwargs) - flux_obs) ** 2)
