"""SYN++'s source function: the light each line scatters (tutorial 4).

A line scatters the light that reaches it. The simplest guess, S = W B, takes
that light to be the photosphere's, diluted by distance. SYN++ instead adds up
the light arriving from every direction, as the gas sees it:

    S_j(v) = 1/2 integral over mu of I_j(v, mu)

Each ray starts on the photosphere (with Doppler-shifted blackbody light) or at
the outer edge (with none). On its way in, the light shifts to the red as seen
by the gas around it, so it passes through the resonances of every bluer line
first; each one dims it and adds its own scattered light. This is line overlap,
and it matters for the iron-group ions, which have thousands of lines close
together.

S_j depends on S_i for bluer lines i, so the lines (or bins) are solved blue to
red, one at a time, with lax.scan. S is kept on a radial grid of speeds from
v_phot to v_outer, as in SYN++, and read off it by linear interpolation.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .blackbody import shifted_planck
from .constants import C, EDGE_WIDTH, V_REF
from .opacity import tau_profile

sig = jax.nn.sigmoid


def radial_grid(v_phot, v_outer=40000.0, n_v=100):
    """n_v speeds (km/s), evenly spaced from v_phot to v_outer, as in SYN++."""
    return v_phot + jnp.arange(n_v) * (v_outer - v_phot) / (n_v - 1)


def interp_radial(row, v, v_phot, v_outer=40000.0):
    """Linear interpolation of `row`, given on radial_grid, at speeds v (any shape).

    Speeds outside the grid take the value at its nearer end.
    """
    n_v = row.shape[-1]
    x = jnp.clip((v - v_phot) / ((v_outer - v_phot) / (n_v - 1)), 0.0, n_v - 1.0)
    k = jnp.clip(jnp.floor(x).astype(int), 0, n_v - 2)
    f = x - k
    return row[k] * (1.0 - f) + row[k + 1] * f


class Rays(NamedTuple):
    """The rays that bring light to each point of the radial grid.

    Each grid point gets 2 n_mu rays: n_mu that start on the photosphere and
    n_mu that start at the outer edge. Arrays have shape (n_v * 2 n_mu,), with
    the rays of each grid point together.
    v: speed of the point the ray arrives at (km/s).
    mu: cosine of the angle between the light's direction of travel and the
        outward radius at the point (mu = 1: light coming straight out).
    length: speed difference between the point and the ray's start (km/s). The
        light shifts to the red by this much on the way.
    weight: d mu / 2, so that sum(weight * I) is the mean intensity.
    phot: 1 for rays that start on the photosphere, 0 for rays from the outer edge.
    """
    v: jnp.ndarray
    mu: jnp.ndarray
    length: jnp.ndarray
    weight: jnp.ndarray
    phot: jnp.ndarray


def make_rays(v_phot, v_outer=40000.0, n_v=100, n_mu=10):
    """Rays for every point of radial_grid(v_phot, v_outer, n_v), as in SYN++.

    From a point at speed v the photosphere fills the directions mu > mu_crit,
    mu_crit = sqrt(1 - v_phot^2 / v^2). Each range of mu gets n_mu rays at the
    midpoints of equal steps, so the grid moves smoothly with v_phot.
    """
    v = radial_grid(v_phot, v_outer, n_v)[:, None]
    mu_crit = jnp.sqrt(jnp.clip(1.0 - (v_phot / v) ** 2, 1e-12))
    k = jnp.arange(n_mu) + 0.5
    d_in, d_out = (1.0 - mu_crit) / n_mu, (1.0 + mu_crit) / n_mu
    mu_in = 1.0 - k * d_in                      # light from the photosphere
    mu_out = mu_crit - k * d_out                # light from the outer edge
    # How far back each ray starts: the distance s along -n to the photosphere
    # (nearer root of |r - s n| = v_phot) or to the outer edge (|r - s n| = v_outer).
    len_in = v * mu_in - jnp.sqrt(jnp.clip(v**2 * (mu_in**2 - 1.0) + v_phot**2, 1e-6))
    len_out = v * mu_out + jnp.sqrt(jnp.clip(v**2 * (mu_out**2 - 1.0) + v_outer**2, 1e-6))
    both = lambda a, b: jnp.concatenate([a * jnp.ones_like(mu_in), b * jnp.ones_like(mu_out)], 1).ravel()
    return Rays(v=both(v, v), mu=both(mu_in, mu_out), length=both(len_in, len_out),
                weight=both(0.5 * d_in, 0.5 * d_out), phot=both(1.0, 0.0))


def source_function(params, lam0, tau0, window, v_outer=40000.0, n_v=100, n_mu=10,
                    width=EDGE_WIDTH, v_ref=V_REF):
    """Source function of every line (or bin) on the radial grid, shape (N, n_v).

    lam0, tau0: wavelengths (angstroms, sorted blue to red) and optical depths at
        v_ref of the lines or bins: shape (N,) for one ion, or (N, K) with one
        column per ion, each falling off with speed by its own parameters.
    window: how many bluer lines can reach each line (static). A bluer line
        lam_i acts on light at lam_j a speed d = c (lam_j / lam_i - 1) back along
        the ray, and no ray is longer than 2 v_outer, so window must cover every
        lam_i > lam_j / (1 + 2 v_outer / c). make_bins works it out.
    width: soft edges (km/s): at the start of each ray, where SYN++ stops sharply,
        and at v_min and v_max.

    Light reaching a point along one ray, at line j's wavelength:
        I = I_0 prod_i exp(-tau_i) + sum_i S_i (1 - exp(-tau_i)) (lam_i/lam_j)^5 prod_{k>i} exp(-tau_k)
    with I_0 the photosphere's light, B(lam_j s) s^5, s = 1 / (1 + length / c),
    and tau_i, S_i taken where the ray meets line i. The (lam_i/lam_j)^5 carries
    line i's light, sent at lam_i, into the frame of the gas at the point.
    """
    v_phot, t_phot = params["v_phot"], params["t_phot"]
    rays = make_rays(v_phot, v_outer, n_v, n_mu)
    # Light from the start of each ray, as the gas at the point sees it (line j's
    # wavelength, scaled per line inside the loop).
    shift = 1.0 / (1.0 + rays.length / C)
    # `window` empty lines in front, so every line has `window` lines before it.
    tau0 = tau0.reshape(lam0.shape[0], -1)
    lam_pad = jnp.concatenate([jnp.full(window, lam0[0]), lam0])
    tau_pad = jnp.concatenate([jnp.zeros((window, tau0.shape[1])), tau0])

    @jax.checkpoint  # recompute inside each step when differentiating: saves memory
    def one_line(previous, j):
        """previous: S of the `window` lines before line j, shape (window, n_v)."""
        lam_j = lam_pad[j + window]
        lam_i = jax.lax.dynamic_slice(lam_pad, (j,), (window,))
        tau_i = jax.lax.dynamic_slice_in_dim(tau_pad, j, window, 0)   # (window, K)
        d = C * (lam_j / lam_i - 1.0)[:, None]                  # (window, 1)
        # Speed of the gas where each ray meets each bluer line.
        r2 = rays.v**2 + d**2 - 2.0 * rays.v * d * rays.mu
        v_meet = jnp.sqrt(jnp.clip(r2, 1e-6))                   # (window, rays)
        on_ray = sig((rays.length - d) / width)                 # met before the ray's start?
        tau = jnp.einsum("wk,wrk->wr", tau_i, tau_profile(v_meet, params, width, v_ref)) * on_ray
        S_meet = jax.vmap(interp_radial, in_axes=(0, 0, None, None))(previous, v_meet, v_phot, v_outer)
        glow = S_meet * (1.0 - jnp.exp(-tau)) * (lam_i / lam_j)[:, None] ** 5
        # Light from line i is dimmed by every redder line it then passes.
        later = jnp.cumsum(tau[::-1], 0)[::-1] - tau
        I0 = rays.phot * shifted_planck(lam_j, t_phot, shift)
        I = I0 * jnp.exp(-jnp.sum(tau, 0)) + jnp.sum(glow * jnp.exp(-later), 0)
        S_j = jnp.sum((I * rays.weight).reshape(n_v, 2 * n_mu), 1)
        return jnp.concatenate([previous[1:], S_j[None]], 0), S_j

    _, S = jax.lax.scan(one_line, jnp.zeros((window, n_v)), jnp.arange(lam0.shape[0]))
    return S
