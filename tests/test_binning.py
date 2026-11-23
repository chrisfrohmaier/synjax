"""Line binning and windows: same physics as line mode, fewer steps."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from synjax import C, SI2_PLACEHOLDER as SI2, line_taus, make_bins, spectrum
from synjax.binning import binned_taus, window_start


def test_one_bin_per_line_equals_line_mode(params, lam):
    exact = spectrum(params, lam, SI2)
    windowed = spectrum(params, lam, SI2, bins=make_bins(SI2, bin_width=None))
    assert float(jnp.abs(windowed - exact).max()) < 1e-12


def test_binning_keeps_total_depth(params):
    bins = make_bins(SI2)
    _, tau = binned_taus(params, SI2, bins)
    assert bins.lam.shape[0] < SI2.lam0.shape[0], "4128 and 4131 A share a 300 km/s bin"
    assert jnp.allclose(tau.sum(), line_taus(params, SI2).sum(), rtol=1e-12)


def test_weighted_position_is_exact_for_lone_lines(params):
    bins = make_bins(SI2)
    pos, _ = binned_taus(params, SI2, bins)
    counts = np.bincount(np.asarray(bins.index))
    lone = counts == 1
    lines_of = {int(b): float(l) for l, b in zip(SI2.lam0, bins.index)}
    assert np.allclose(np.asarray(pos)[lone], [lines_of[b] for b in np.where(lone)[0]], rtol=1e-12)


def test_binned_close_to_line_mode(params, lam):
    exact = spectrum(params, lam, SI2)
    assert float(jnp.abs(spectrum(params, lam, SI2, bins=make_bins(SI2)) - exact).max()) < 2e-3
    assert float(jnp.abs(spectrum(params, lam, SI2, bins=make_bins(SI2, position="centre")) - exact).max()) < 2e-2


def test_window_holds_every_reachable_bin():
    """Every bin with lam0 within lam (1 -/+ v_outer/c) lies inside the scanned slice."""
    lam0 = np.exp(np.random.default_rng(1).uniform(np.log(3000), np.log(9000), 500))
    ion = SI2._replace(lam0=jnp.asarray(np.sort(lam0)), log_gf=jnp.zeros(500), e_low=jnp.zeros(500),
                       mask=jnp.ones(500))
    bins = make_bins(ion, v_outer=40000.0)
    b = 40000.0 / C
    centres = np.asarray(bins.lam)
    for l in np.linspace(3500, 7500, 97):
        start = int(window_start(bins, l))
        inside = set(range(start, start + bins.window))
        need = np.where((centres > l * (1 - b)) & (centres < l * (1 + b)))[0]
        assert set(need) <= inside, l


def test_bins_reject_larger_v_outer(params, lam):
    with pytest.raises(ValueError):
        spectrum(params, lam, SI2, bins=make_bins(SI2, v_outer=30000.0), v_outer=40000.0)


def test_binned_gradients_match_finite_difference(params, lam):
    bins = make_bins(SI2)
    target = spectrum({**params, "log_tau": 0.45, "t_exc": 9500.0}, lam, SI2, bins=bins)
    loss = jax.jit(lambda p: jnp.sum((spectrum(p, lam, SI2, bins=bins) - target) ** 2))
    grads = jax.grad(loss)(params)
    for key, h in [("log_tau", 1e-4), ("t_exc", 1.0), ("v_phot", 1.0)]:
        fd = (loss({**params, key: params[key] + h}) - loss({**params, key: params[key] - h})) / (2 * h)
        assert abs(float(grads[key]) - float(fd)) < 0.02 * abs(float(fd)), key
