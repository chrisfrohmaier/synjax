"""Several ions at once, depths at v_ref, and SYN++'s unflattened output with the warp."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from synjax import (SI2_PLACEHOLDER as SI2, beam_grid, combine_ions, make_bins, make_ion, spectrum,
                    synpp_units, warp)
from synjax.binning import binned_taus

# Ca II H&K and the infrared triplet: wavelength (A), log10(gf), lower-level energy (eV).
# Rounded values, for tests only.
_CA2 = np.array([[3933.66, 0.134, 0.0], [3968.47, -0.180, 0.0], [8498.02, -1.312, 1.692],
                 [8542.09, -0.362, 1.700], [8662.14, -0.623, 1.692]])
CA2 = make_ion(*_CA2.T, ref=_CA2[0])
LAM = jnp.linspace(3500.0, 9000.0, 300)


def two_ion_params(params, **changes):
    """Si II from the shared fixture, Ca II detached above it."""
    p = {k: jnp.array([v, w]) for k, (v, w) in dict(
        log_tau=(params["log_tau"], 1.0), t_exc=(params["t_exc"], 8000.0),
        v_min=(params["v_min"], 12500.0), v_max=(params["v_max"], 25000.0),
        v_e=(params["v_e"], 1500.0)).items()}
    return {**p, "v_phot": params["v_phot"], "t_phot": params["t_phot"], **changes}


def one(p, k):
    """Ion k's entries of two-ion parameters."""
    return {key: (v[k] if jnp.ndim(v) else v) for key, v in p.items()}


@pytest.fixture
def both():
    return combine_ions([SI2, CA2])


def test_combine_ions_sorts_and_tags(both):
    lam = np.asarray(both.lam0)
    assert np.all(np.diff(lam) >= 0) and both.n_ions == 2
    assert int(both.species.sum()) == 5 and both.ref.shape == (2, 3)
    assert np.allclose(np.asarray(both.lam0)[np.asarray(both.species) == 1], _CA2[:, 0])


@pytest.mark.parametrize("binned", [False, True])
def test_switched_off_ion_changes_nothing(params, both, binned):
    p = two_ion_params(params, log_tau=jnp.array([params["log_tau"], -30.0]))
    kw = lambda ion: dict(bins=make_bins(ion)) if binned else {}
    alone = spectrum(one(p, 0), LAM, SI2, **kw(SI2))
    assert float(jnp.abs(spectrum(p, LAM, both, **kw(both)) - alone).max()) < 1e-10


def test_order_of_ions_does_not_matter(params, both):
    p = two_ion_params(params)
    swapped = {k: (v[::-1] if jnp.ndim(v) else v) for k, v in p.items()}
    other = combine_ions([CA2, SI2])
    a = spectrum(p, LAM, both, bins=make_bins(both))
    b = spectrum(swapped, LAM, other, bins=make_bins(other))
    assert float(jnp.abs(a - b).max()) < 1e-12


def test_same_ion_twice_adds_depths(params):
    """Two copies of Si II with half the depth each give Si II once (binned, so both
    copies share every bin)."""
    twice = combine_ions([SI2, SI2])
    p = {**params, "log_tau": jnp.full(2, params["log_tau"] - np.log10(2.0))}
    a = spectrum(p, LAM, twice, bins=make_bins(twice))
    b = spectrum(params, LAM, SI2, bins=make_bins(SI2))
    assert float(jnp.abs(a - b).max()) < 1e-12


def test_bins_hold_one_depth_per_ion(params, both):
    p = two_ion_params(params)
    bins = make_bins(both)
    _, tau = binned_taus(p, both, bins)
    assert tau.shape == (bins.lam.shape[0], 2)
    _, tau_si = binned_taus(one(p, 0), SI2, make_bins(SI2))
    assert jnp.allclose(tau[:, 0].sum(), tau_si.sum(), rtol=1e-12)


def test_v_ref_only_relabels_log_tau(params, both):
    """Moving v_ref by dv and log_tau by -dv / (v_e ln 10) leaves every depth alone."""
    p = two_ion_params(params)
    dv = 1500.0
    q = {**p, "log_tau": p["log_tau"] - dv / (p["v_e"] * np.log(10.0))}
    a = spectrum(p, LAM, both, bins=make_bins(both), v_ref=10000.0)
    b = spectrum(q, LAM, both, bins=make_bins(both), v_ref=10000.0 + dv)
    assert float(jnp.abs(a - b).max()) < 1e-12


def test_wrong_number_of_entries_rejected(params, both):
    with pytest.raises(ValueError):
        spectrum({**two_ion_params(params), "v_e": jnp.ones(3)}, LAM, both)


def test_warp_polynomial():
    p = dict(a0=0.9, a1=-1.5, a2=2.0)
    x = LAM / 6500.0 - 1.0
    assert jnp.allclose(warp(LAM, p), 0.9 - 1.5 * x + 2.0 * x**2, rtol=1e-14)
    assert jnp.allclose(warp(LAM, {}), 1.0)


def test_unflattened_continuum_in_synpp_units(params):
    """With no lines, flatten=False gives SYN++'s bare photosphere: the mean over the
    disc of its Doppler-shifted B_nu, over the peak of B_nu, divided by (lam / 6500)^2.
    SYN++'s blackbody is written out here as in ES_Blackbody.cc."""
    T = params["t_phot"]
    flux = spectrum({**params, "log_tau": -30.0}, LAM, SI2, flatten=False)
    p, w, inner = (np.asarray(a) for a in beam_grid(params["v_phot"]))
    s = 1.0 + np.sqrt(np.clip(params["v_phot"]**2 - p**2, 0, None)) / 299792.458  # z_phot / c
    owl = 50994.364 / (np.asarray(LAM)[:, None] * s) / (T / 1000.0)
    bb = owl**3 * np.expm1(2.82143937212) / np.expm1(2.82143937212 * owl) * s**3
    expected = (bb * w * inner).sum(1) / (w * inner).sum() / (np.asarray(LAM) / 6500.0) ** 2
    # SYN++'s x = 2.82143937212 * 50994.364 / (lam T) uses hc/k to 2e-6.
    assert np.allclose(np.asarray(flux), expected, rtol=2e-5)


def test_flattened_is_unflattened_over_continuum(params, both):
    p = two_ion_params(params, a0=1.3, a1=-0.7, a2=0.4)
    raw = spectrum(p, LAM, both, flatten=False)
    bare = spectrum({**p, "log_tau": jnp.full(2, -30.0)}, LAM, both, flatten=False)
    flat = spectrum(p, LAM, both)
    assert jnp.allclose(raw / bare, flat, rtol=1e-10)
    assert jnp.allclose(spectrum({**p, "a0": 2.6, "a1": -1.4, "a2": 0.8}, LAM, both, flatten=False),
                        2 * raw, rtol=1e-12)


def test_synpp_units_scale_with_temperature():
    """Only the peak of B_nu sets the scale: lam_peak^3, with lam_peak proportional to 1/T."""
    assert synpp_units(6000.0) / synpp_units(12000.0) == pytest.approx(8.0, rel=1e-12)


def test_steep_falloff_stays_finite(params, both):
    """A tiny v_e makes exp((v_ref - v) / v_e) overflow without the cap in tau_profile."""
    p = two_ion_params(params, v_e=jnp.array([5.0, 1500.0]))
    loss = lambda q: jnp.sum(spectrum(q, LAM[::10], both) ** 2)
    grads = jax.grad(loss)(p)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
