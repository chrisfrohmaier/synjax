"""Sanity checks on the Si II forward model."""
import jax
import jax.numpy as jnp

from synjax import SI2_PLACEHOLDER as SI2, C, beam_grid, doppler_factor, planck, resonance_point, shifted_planck, spectrum


def test_p_cygni_shape(params, lam):
    flux = jax.jit(spectrum)(params, lam, SI2)
    window = (lam > 6000) & (lam < 6500)
    i_min = jnp.argmin(jnp.where(window, flux, 9.0))
    v_min = C * (1 - float(lam[i_min]) / 6355.0)
    assert 9000 < v_min < 12500, "absorption minimum should sit near v_phot"
    assert float(flux[i_min]) < 0.8, "Si II should give a clear dip"
    assert float(flux.max()) > 1.05, "there should be an emission peak"


def test_no_lines_gives_flat_continuum(params, lam):
    flux = spectrum({**params, "log_tau": -8.0}, lam, SI2)
    assert jnp.allclose(flux, 1.0, atol=1e-4)


def test_resonance_point_inverts_doppler_factor():
    """Light seen at lam_obs from gas at the resonance point has the line's wavelength
    in the gas's frame."""
    lam_obs = jnp.array([6000.0, 6347.11, 6500.0])
    z, v = resonance_point(lam_obs, 6347.11, 5000.0)
    assert jnp.allclose(lam_obs * doppler_factor(z), 6347.11, rtol=1e-12)
    assert z[0] > 0 > z[2], "blueshifted light comes from gas moving towards us"
    assert jnp.allclose(v, jnp.sqrt(5000.0**2 + z**2))


def test_shifted_planck():
    lam = jnp.linspace(3000.0, 9000.0, 7)
    assert jnp.allclose(shifted_planck(lam, 12000.0, 1.0), planck(lam, 12000.0))
    # I_lam lam^5 (the same as I_nu / nu^3) is unchanged by the shift.
    s = 1.05
    assert jnp.allclose(shifted_planck(lam, 12000.0, s) * lam**5,
                        planck(lam * s, 12000.0) * (lam * s)**5, rtol=1e-12)


def test_beam_grid():
    p, weight, inner = beam_grid(11000.0, n_inner=60, n_outer=160, v_outer=40000.0)
    assert int(inner.sum()) == 60 and jnp.all(p[inner == 1] < 11000.0) and jnp.all(p[inner == 0] > 11000.0)
    # The midpoint rule is exact for the ring area integral of p dp.
    assert jnp.allclose(weight.sum(), 40000.0**2 / 2, rtol=1e-12)
    assert jnp.allclose(weight[inner == 1].sum(), 11000.0**2 / 2, rtol=1e-12)


def test_converged_in_beams(params, lam):
    coarse = spectrum(params, lam, SI2)
    fine = spectrum(params, lam, SI2, n_inner=120, n_outer=320)
    assert float(jnp.abs(coarse - fine).max()) < 0.005
