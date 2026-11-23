"""Formal integral and flux (tutorial sections 6 to 8).

One beam: lax.scan over lines, sorted blue to red (the order the beam meets them).
All beams and wavelengths: vmap. Flux: midpoint rule over impact parameter on a
grid tied to v_phot, normalised by the bare photosphere's flux.
"""
import jax
import jax.numpy as jnp

from .blackbody import shifted_planck
from .geometry import doppler_factor, resonance_point, dilution
from .opacity import line_taus, tau_profile
from .binning import binned_taus, window_start

sig = jax.nn.sigmoid


def beam_grid(v_phot, n_inner=60, n_outer=160, v_outer=40000.0):
    """Impact parameters p (km/s), ring weights p dp, and a 1/0 flag for beams that
    start on the photosphere.

    n_inner beams sit at the midpoints of equal steps from 0 to v_phot, and n_outer
    from v_phot to v_outer, as in SYN++. No beam lands on the photosphere's edge,
    so no soft edge is needed there, and the grid moves smoothly with v_phot.
    """
    dp_in = v_phot / n_inner
    dp_out = (v_outer - v_phot) / n_outer
    p = jnp.concatenate([(jnp.arange(n_inner) + 0.5) * dp_in,
                         v_phot + (jnp.arange(n_outer) + 0.5) * dp_out])
    dp = jnp.concatenate([jnp.full(n_inner, dp_in), jnp.full(n_outer, dp_out)])
    inner = jnp.concatenate([jnp.ones(n_inner), jnp.zeros(n_outer)])
    return p, p * dp, inner


def photosphere_light(p_imp, inner, lam_obs, params):
    """Light leaving the photosphere along a beam, as we see it, and where the beam meets it.

    The photosphere's surface at z_phot moves towards us, so we see its light blueshifted.
    Returns (intensity, z_phot); both are zero for beams that miss the photosphere.
    """
    v_phot = params["v_phot"]
    z_phot = jnp.sqrt(jnp.clip(v_phot**2 - p_imp**2, 1e-6)) * inner
    I = inner * shifted_planck(lam_obs, params["t_phot"], doppler_factor(z_phot))
    return I, z_phot


def trace_beam(p_imp, inner, lam_obs, lam0, tau0, params, width=200.0):
    """Intensity leaving one beam (impact parameter p_imp, km/s) at wavelength lam_obs.

    inner is 1 if the beam starts on the photosphere, else 0. lam0 and tau0 must be
    sorted blue to red. At each resonance point:
        I_out = I_in exp(-tau) + S (1 - exp(-tau)),   S = W B(lam0, T_phot) (lam0/lam_obs)^5
    S is the gas's diluted photospheric light at the line's own wavelength, carried
    into our frame by the Doppler factor lam0 / lam_obs.
    """
    v_phot, t_phot = params["v_phot"], params["t_phot"]
    I_phot, z_phot = photosphere_light(p_imp, inner, lam_obs, params)

    def step(I, line):
        l0, t0 = line
        z, v = resonance_point(lam_obs, l0, p_imp)
        visible = 1.0 - inner * sig((z_phot - z) / width)  # hide gas behind the photosphere
        tau = t0 * tau_profile(v, params, width) * visible
        S = dilution(v, v_phot) * shifted_planck(lam_obs, t_phot, l0 / lam_obs)
        return I * jnp.exp(-tau) + S * (1.0 - jnp.exp(-tau)), None

    I_final, _ = jax.lax.scan(step, I_phot, (lam0, tau0))
    return I_final


def spectrum(params, lam, ion, bins=None, n_inner=60, n_outer=160, v_outer=40000.0,
             width=200.0):
    """Synthetic spectrum for one ion, normalised to the bare photosphere's continuum.

    params: dict with log_tau, t_exc, v_min, v_max, v_e, v_phot, t_phot.
    ion: an Ion (lines already sorted blue to red), from synjax.atomic.load_ion.
    bins: Bins from synjax.binning.make_bins. With bins, line depths are summed into
        bins and each wavelength scans only the bins that can reach it; needed for
        ions with many lines, and much faster to differentiate. Without, every
        wavelength scans every line.
    n_inner, n_outer, v_outer: beam grid (see beam_grid); v_outer must exceed v_max,
        and must not exceed the v_outer the bins were made for.
    """
    p, weight, inner = beam_grid(params["v_phot"], n_inner, n_outer, v_outer)
    if bins is None:
        lam0, tau0 = ion.lam0, line_taus(params, ion)
        nearby = lambda l: (lam0, tau0)
    else:
        if v_outer > bins.v_outer:
            raise ValueError(f"bins were sized for v_outer = {bins.v_outer}, not {v_outer}")
        lam0, tau0 = binned_taus(params, ion, bins)

        def nearby(l):
            start = window_start(bins, l)
            cut = lambda a: jax.lax.dynamic_slice(a, (start,), (bins.window,))
            return cut(lam0), cut(tau0)

    def one_wavelength(l):
        l0, t0 = nearby(l)
        beam = lambda pb, inn: trace_beam(pb, inn, l, l0, t0, params, width)
        I = jax.vmap(beam)(p, inner)
        I_cont, _ = jax.vmap(lambda pb, inn: photosphere_light(pb, inn, l, params))(p, inner)
        return jnp.sum(I * weight) / jnp.sum(I_cont * weight)

    return jax.vmap(one_wavelength)(lam)
