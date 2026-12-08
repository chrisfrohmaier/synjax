"""Formal integral and flux (tutorial 1 sections 6 to 8; source function, tutorial 4).

One beam: lax.scan over lines, sorted blue to red (the order the beam meets them).
All beams and wavelengths: vmap. Flux: midpoint rule over impact parameter on a
grid tied to v_phot, normalised by the bare photosphere's flux.
"""
import jax
import jax.numpy as jnp

from .blackbody import planck, shifted_planck
from .geometry import doppler_factor, resonance_point, dilution
from .opacity import line_taus, tau_profile
from .binning import binned_taus, window_start
from .constants import EDGE_WIDTH
from .source import interp_radial, source_function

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


def trace_beam(p_imp, inner, lam_obs, lam0, tau0, params, width=EDGE_WIDTH, S=None,
               v_outer=40000.0):
    """Intensity leaving one beam (impact parameter p_imp, km/s) at wavelength lam_obs.

    inner is 1 if the beam starts on the photosphere, else 0. lam0 and tau0 must be
    sorted blue to red. At each resonance point:
        I_out = I_in exp(-tau) + S (1 - exp(-tau)) (lam0/lam_obs)^5
    The factor (lam0/lam_obs)^5 carries the line's light, sent at lam0 in the gas's
    frame, into ours.
    S: each line's source function on the radial grid, shape (lines, n_v), from
        source_function (tutorial 4). If None, the photosphere's diluted light,
        S = W B(lam0, T_phot) (tutorial 1).
    """
    v_phot, t_phot = params["v_phot"], params["t_phot"]
    I_phot, z_phot = photosphere_light(p_imp, inner, lam_obs, params)
    dilute = S is None
    if dilute:
        S = jnp.zeros((lam0.shape[0], 1))  # unused; keeps the scan's inputs the same

    def step(I, line):
        l0, t0, row = line
        z, v = resonance_point(lam_obs, l0, p_imp)
        visible = 1.0 - inner * sig((z_phot - z) / width)  # hide gas behind the photosphere
        tau = t0 * tau_profile(v, params, width) * visible
        if dilute:
            S_here = dilution(v, v_phot) * planck(l0, t_phot)
        else:
            S_here = interp_radial(row, v, v_phot, v_outer)
        glow = S_here * (l0 / lam_obs) ** 5
        return I * jnp.exp(-tau) + glow * (1.0 - jnp.exp(-tau)), None

    I_final, _ = jax.lax.scan(step, I_phot, (lam0, tau0, S))
    return I_final


def spectrum(params, lam, ion, bins=None, n_inner=60, n_outer=160, v_outer=40000.0,
             width=EDGE_WIDTH, source="full", n_v=100, n_mu=10):
    """Synthetic spectrum for one ion, normalised to the bare photosphere's continuum.

    params: dict with log_tau, t_exc, v_min, v_max, v_e, v_phot, t_phot.
    ion: an Ion (lines already sorted blue to red), from synjax.atomic.load_ion.
    bins: Bins from synjax.binning.make_bins. With bins, line depths are summed into
        bins and each wavelength scans only the bins that can reach it; needed for
        ions with many lines, and much faster to differentiate. Without, every
        wavelength scans every line.
    n_inner, n_outer, v_outer: beam grid (see beam_grid); v_outer must exceed v_max,
        and must not exceed the v_outer the bins were made for.
    width: width (km/s) of the soft edges that stand in for SYN++'s hard ones
        (v_min, v_max, the photosphere, the start of each source-function ray);
        EDGE_WIDTH, 50 km/s, by default.
    source: "full" (default, as SYN++): light reaching the gas from every direction,
        dimmed and added to by bluer lines (source_function, tutorial 4), on a
        grid of n_v speeds and 2 n_mu directions. "dilute": the photosphere's
        light diluted by distance, S = W B; much cheaper, and close for ions
        with few, well-separated lines.
    """
    if source not in ("full", "dilute"):
        raise ValueError("source must be 'full' or 'dilute'")
    p, weight, inner = beam_grid(params["v_phot"], n_inner, n_outer, v_outer)
    if bins is None:
        lam0, tau0 = ion.lam0, line_taus(params, ion)
        source_window = lam0.shape[0]
    else:
        if v_outer > bins.v_outer:
            raise ValueError(f"bins were sized for v_outer = {bins.v_outer}, not {v_outer}")
        lam0, tau0 = binned_taus(params, ion, bins)
        source_window = bins.source_window
    full = source == "full"
    S = source_function(params, lam0, tau0, source_window, v_outer, n_v, n_mu, width) if full else None

    def nearby(l):
        arrays = (lam0, tau0, S) if full else (lam0, tau0)
        if bins is not None:
            start = window_start(bins, l)
            arrays = tuple(jax.lax.dynamic_slice_in_dim(a, start, bins.window, 0) for a in arrays)
        return arrays if full else (*arrays, None)

    def one_wavelength(l):
        l0, t0, S0 = nearby(l)
        beam = lambda pb, inn: trace_beam(pb, inn, l, l0, t0, params, width, S0, v_outer)
        I = jax.vmap(beam)(p, inner)
        I_cont, _ = jax.vmap(lambda pb, inn: photosphere_light(pb, inn, l, params))(p, inner)
        return jnp.sum(I * weight) / jnp.sum(I_cont * weight)

    return jax.vmap(one_wavelength)(lam)
