"""SYN++'s source function: light from every direction, with line overlap."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from synjax import (C, SI2_PLACEHOLDER as SI2, dilution, interp_radial, make_bins, make_rays,
                    planck, radial_grid, shifted_planck, source_function, spectrum)

T_PHOT = 12000.0


def params_for(v_phot, **kw):
    return dict(log_tau=0.5, t_exc=10000., v_min=v_phot, v_max=30000., v_e=2000.,
                v_phot=v_phot, t_phot=T_PHOT, **kw)


def test_interp_radial_exact_for_straight_lines():
    v = radial_grid(11000.0, 40000.0, 50)
    row = 3.0 + 2e-4 * v
    at = jnp.array([11000.0, 11234.5, 25000.0, 39999.0])
    assert jnp.allclose(interp_radial(row, at, 11000.0, 40000.0), 3.0 + 2e-4 * at, rtol=1e-12)


def test_ray_weights():
    """Weights add to 1 over all directions, and to the dilution factor W over the
    directions that see the photosphere."""
    rays = make_rays(11000.0, 40000.0, n_v=30, n_mu=8)
    v = radial_grid(11000.0, 40000.0, 30)
    total = (rays.weight).reshape(30, 16).sum(1)
    phot = (rays.weight * rays.phot).reshape(30, 16).sum(1)
    assert jnp.allclose(total, 1.0, rtol=1e-12)
    assert jnp.allclose(phot[1:], dilution(v[1:], 11000.0), rtol=1e-9)


def test_lone_line_sees_doppler_shifted_photosphere():
    """With no bluer lines, S is the mean over directions of the photosphere's light,
    shifted by each ray's length: 1/2 integral of B(lam s) s^5 over mu > mu_crit."""
    lam0, v_phot = jnp.array([6000.0]), 11000.0
    S = source_function(params_for(v_phot), lam0, jnp.array([1.0]), window=1, n_v=20, n_mu=400)[0]
    for k, v in enumerate(np.asarray(radial_grid(v_phot, 40000.0, 20))):
        if k == 0:
            continue
        mu_c = np.sqrt(1 - (v_phot / v) ** 2)

        def light(mu):
            length = v * mu - np.sqrt(v**2 * (mu**2 - 1) + v_phot**2)
            return float(shifted_planck(6000.0, T_PHOT, 1 / (1 + length / C)))

        expected = 0.5 * quad(light, mu_c, 1.0)[0]
        assert abs(float(S[k]) / expected - 1) < 1e-4, v


def test_low_speeds_give_dilute_source():
    """At low speeds the Doppler shifts vanish and S tends to W B."""
    v_phot = 100.0
    S = source_function(params_for(v_phot), jnp.array([6000.0]), jnp.array([1.0]), window=1,
                        v_outer=400.0, n_v=20)[0]
    v = radial_grid(v_phot, 400.0, 20)[1:]
    assert jnp.allclose(S[1:], dilution(v, v_phot) * planck(6000.0, T_PHOT), rtol=3e-3)


def test_bluer_line_changes_redder_line_only():
    """A strong line 3000 km/s to the blue changes the redder line's source: it dims
    light from the photosphere and adds its own glow to rays from the outer edge,
    which otherwise bring no light. The redder line has no effect on the bluer one."""
    lam_red = 6000.0
    lam0 = jnp.array([lam_red / (1 + 3000.0 / C), lam_red])
    p = params_for(11000.0)
    both = source_function(p, lam0, jnp.array([50.0, 1.0]), window=2)
    alone_red = source_function(p, lam0, jnp.array([0.0, 1.0]), window=2)
    alone_blue = source_function(p, lam0, jnp.array([50.0, 0.0]), window=2)
    assert jnp.allclose(both[0], alone_blue[0], rtol=1e-12)
    assert float(jnp.max(jnp.abs(both[1] / alone_red[1] - 1))) > 0.2


def test_line_beyond_longest_ray_has_no_effect():
    """No ray is longer than 2 v_outer, so a line further to the blue than that is never met."""
    lam_red = 6000.0
    lam0 = jnp.array([lam_red / (1 + 2.3 * 40000.0 / C), lam_red])
    p = params_for(11000.0)
    with_far = source_function(p, lam0, jnp.array([50.0, 1.0]), window=2)
    without = source_function(p, lam0, jnp.array([0.0, 1.0]), window=2)
    assert jnp.allclose(with_far[1], without[1], rtol=1e-12)


def test_source_window_holds_every_reachable_bin():
    """Every bin within lam_j / (1 + 2 v_outer / c) of bin j lies in the source window."""
    lam0 = np.sort(np.exp(np.random.default_rng(2).uniform(np.log(2000), np.log(9000), 800)))
    ion = SI2._replace(lam0=jnp.asarray(lam0), log_gf=jnp.zeros(800), e_low=jnp.zeros(800),
                       mask=jnp.ones(800))
    bins = make_bins(ion, v_outer=40000.0)
    centres = np.asarray(bins.lam)
    for j in range(len(centres)):
        reach = np.sum((centres < centres[j]) & (centres > centres[j] / (1 + 2 * 40000.0 / C)))
        assert reach <= bins.source_window, j


def test_full_and_dilute_sources_agree_roughly(params, lam):
    """For Si II's few, well-separated lines the two sources differ only a little."""
    full = spectrum(params, lam, SI2)
    dilute = spectrum(params, lam, SI2, source="dilute")
    gap = float(jnp.abs(full - dilute).max())
    assert 1e-4 < gap < 0.03


def test_source_converged_in_grid(params, lam):
    coarse = spectrum(params, lam, SI2)
    fine = spectrum(params, lam, SI2, n_v=200, n_mu=20)
    assert float(jnp.abs(coarse - fine).max()) < 0.003


def test_unknown_source_rejected(params, lam):
    with pytest.raises(ValueError):
        spectrum(params, lam, SI2, source="exact")


def test_source_function_gradients_finite(params):
    lam0 = jnp.array([5900.0, 6000.0, 6100.0])
    f = lambda p: jnp.sum(source_function(p, lam0, jnp.array([5.0, 2.0, 1.0]), window=3, n_v=20))
    g = jax.grad(f)(params)
    assert all(np.isfinite(float(x)) for x in g.values())
    assert float(g["v_min"]) != 0.0 and float(g["v_phot"]) != 0.0
