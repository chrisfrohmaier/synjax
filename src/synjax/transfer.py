"""Formal integral and flux (tutorial 1 sections 6 to 8; source function, tutorial 4;
several ions and the warping polynomial, tutorial 5).

One beam: lax.scan over lines, sorted blue to red (the order the beam meets them).
All beams and wavelengths: vmap. Flux: midpoint rule over impact parameter on a
grid tied to v_phot, either normalised by the bare photosphere's flux or, as
SYN++ without `flatten`, in SYN++'s units and times the warping polynomial.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .blackbody import planck, shifted_planck
from .geometry import doppler_factor, resonance_point, dilution
from .opacity import ION_PARAMS, line_taus, per_ion, tau_profile
from .binning import binned_taus, window_start
from .constants import EDGE_WIDTH, V_REF
from .source import interp_radial, source_function

# SYN++'s blackbody (ES_Blackbody.cc) is B_nu divided by its peak value: the peak
# sits at LAM_PEAK_KK / T (angstroms, T in 1000 K), where x = hc / (lam k T) = X_PEAK.
LAM_PEAK_KK = 50994.364
X_PEAK = 2.82143937212
WARP_PIVOT = 6500.0  # angstroms; SYN++ divides by (lam / 6500)^2 and warps in lam / 6500 - 1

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


_CHECKPOINT_STEPS = True  # see trace_beam; False only to measure the difference


def trace_beam(p_imp, inner, lam_obs, lam0, tau0, params, width=EDGE_WIDTH, S=None,
               v_outer=40000.0, v_ref=V_REF):
    """Intensity leaving one beam (impact parameter p_imp, km/s) at wavelength lam_obs.

    inner is 1 if the beam starts on the photosphere, else 0. lam0 and tau0 must be
    sorted blue to red; tau0 is each line's (or bin's) depth at v_ref, shape (N,)
    for one ion or (N, K) with one column per ion. At each resonance point:
        I_out = I_in exp(-tau) + S (1 - exp(-tau)) (lam0/lam_obs)^5
    The factor (lam0/lam_obs)^5 carries the line's light, sent at lam0 in the gas's
    frame, into ours.
    S: each line's source function on the radial grid, shape (lines, n_v), from
        source_function (tutorial 4). If None, the photosphere's diluted light,
        S = W B(lam0, T_phot) (tutorial 1).
    """
    v_phot, t_phot = params["v_phot"], params["t_phot"]
    I_phot, z_phot = photosphere_light(p_imp, inner, lam_obs, params)
    tau0 = tau0.reshape(lam0.shape[0], -1)
    dilute = S is None
    if dilute:
        S = jnp.zeros((lam0.shape[0], 1))  # unused; keeps the scan's inputs the same

    def step(I, line):
        l0, t0, row = line
        z, v = resonance_point(lam_obs, l0, p_imp)
        visible = 1.0 - inner * sig((z_phot - z) / width)  # hide gas behind the photosphere
        tau = jnp.dot(t0, tau_profile(v, params, width, v_ref)) * visible
        if dilute:
            S_here = dilution(v, v_phot) * planck(l0, t_phot)
        else:
            S_here = interp_radial(row, v, v_phot, v_outer)
        glow = S_here * (l0 / lam_obs) ** 5
        return I * jnp.exp(-tau) + glow * (1.0 - jnp.exp(-tau)), None

    # Differentiating a scan stores every step's intermediate values (each ion's
    # profile, sigmoids, exponentials) for every beam and wavelength: about 21 GB for
    # twelve ions over 466 wavelengths. Checkpointing keeps only the intensity
    # carried between steps and recomputes the rest on the way back. The numbers
    # are the same; only memory and time change.
    if _CHECKPOINT_STEPS:
        step = jax.checkpoint(step, prevent_cse=False)
    I_final, _ = jax.lax.scan(step, I_phot, (lam0, tau0, S))
    return I_final


def warp(lam, params):
    """SYN++'s warping polynomial, a0 + a1 x + a2 x^2 with x = lam / 6500 - 1. It
    stands in for everything the model leaves out that changes the spectrum's
    overall shape: reddening, flux calibration, light from below the photosphere
    that is not a blackbody. a0, a1, a2 default to 1, 0, 0."""
    x = lam / WARP_PIVOT - 1.0
    return params.get("a0", 1.0) + x * (params.get("a1", 0.0) + x * params.get("a2", 0.0))


def synpp_units(t_phot):
    """Factor that turns synjax's flux, F_lam in the units of `planck`, per unit
    area of the photosphere's disc, into SYN++'s unflattened output: F_nu over
    the peak of B_nu(T_phot), divided by (lam / 6500)^2. As F_nu = lam^2 F_lam,
    the wavelength cancels and the factor depends on T_phot alone."""
    lam_peak = LAM_PEAK_KK / (t_phot / 1000.0)
    return WARP_PIVOT**2 * lam_peak**3 * np.expm1(X_PEAK)


def ion_params(params, n_ions):
    """params with every per-ion entry as an array of shape (K,). A scalar is
    shared by all K ions; any other length must equal K."""
    out = dict(params)
    for k in ION_PARAMS:
        value = per_ion(params, k)
        if value.shape not in ((1,), (n_ions,)):
            raise ValueError(f"{k} has {value.shape[0]} entries for {n_ions} ions")
        out[k] = jnp.broadcast_to(value, (n_ions,))
    return out


def spectrum(params, lam, ion, bins=None, n_inner=60, n_outer=160, v_outer=40000.0,
             width=EDGE_WIDTH, source="full", n_v=100, n_mu=10, v_ref=V_REF, flatten=True):
    """Synthetic spectrum for one or more ions.

    params: dict with the per-ion parameters log_tau, t_exc, v_min, v_max, v_e
        (scalars for one ion, or arrays with one entry per ion, in the Ion's order)
        and the shared v_phot, t_phot; with flatten=False also the warping
        polynomial's a0, a1, a2 (default 1, 0, 0).
    ion: an Ion (lines already sorted blue to red), from synjax.atomic.load_ion,
        or several ions merged by load_ions or combine_ions.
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
    v_ref: speed (km/s) at which log_tau gives each ion's reference-line depth,
        shared by all ions, as SYN++'s opacity.v_ref. A setting, not fitted.
    flatten: True (default) divides by the bare photosphere's flux, as SYN++'s
        `flatten: Yes`; the warping polynomial then has no effect. False gives
        SYN++'s unflattened output: flux in SYN++'s units (synpp_units) times
        the warping polynomial (warp). Fit real data with flatten=False.
    """
    if source not in ("full", "dilute"):
        raise ValueError("source must be 'full' or 'dilute'")
    params = ion_params(params, ion.n_ions)
    p, weight, inner = beam_grid(params["v_phot"], n_inner, n_outer, v_outer)
    if bins is None:
        lam0, tau0 = ion.lam0, line_taus(params, ion)
        source_window = lam0.shape[0]
    else:
        if v_outer > bins.v_outer:
            raise ValueError(f"bins were sized for v_outer = {bins.v_outer}, not {v_outer}")
        lam0, tau0 = binned_taus(params, ion, bins, width, v_ref)
        source_window = bins.source_window
    full = source == "full"
    S = (source_function(params, lam0, tau0, source_window, v_outer, n_v, n_mu, width, v_ref)
         if full else None)

    def nearby(l):
        arrays = (lam0, tau0, S) if full else (lam0, tau0)
        if bins is not None:
            start = window_start(bins, l)
            arrays = tuple(jax.lax.dynamic_slice_in_dim(a, start, bins.window, 0) for a in arrays)
        return arrays if full else (*arrays, None)

    def one_wavelength(l):
        l0, t0, S0 = nearby(l)
        beam = lambda pb, inn: trace_beam(pb, inn, l, l0, t0, params, width, S0, v_outer, v_ref)
        I = jax.vmap(beam)(p, inner)
        if not flatten:  # per unit area of the photosphere's disc, as SYN++
            return jnp.sum(I * weight) / jnp.sum(inner * weight)
        I_cont, _ = jax.vmap(lambda pb, inn: photosphere_light(pb, inn, l, params))(p, inner)
        return jnp.sum(I * weight) / jnp.sum(I_cont * weight)

    flux = jax.vmap(one_wavelength)(lam)
    if flatten:
        return flux
    return flux * synpp_units(params["t_phot"]) * warp(lam, params)
