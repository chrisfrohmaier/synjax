"""Fitting tools: the parameter box, the L-BFGS fit, Laplace error bars, the NumPyro model."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from synjax import (SI2_PLACEHOLDER as SI2, Box, fit_lbfgs, laplace, numpyro_model, solve_warp,
                    spectrum, spectrum_residuals, warp_terms)

BOUNDS = dict(log_tau=(np.array([-1.0, 0.0]), np.array([2.0, 3.0])), v_phot=(9000.0, 13000.0))


def test_box_round_trip():
    box = Box(BOUNDS)
    p = dict(log_tau=np.array([0.5, 2.0]), v_phot=11000.0, t_phot=1.0)
    u = box.to_unit(p)
    assert box.size == 3 and box.labels() == ["log_tau[0]", "log_tau[1]", "v_phot"]
    assert np.allclose(u, [0.5, 2 / 3, 0.5])
    q = box.to_params(jnp.asarray(u), dict(t_phot=1.0))
    assert np.allclose(q["log_tau"], p["log_tau"]) and float(q["v_phot"]) == pytest.approx(11000.0)
    assert q["t_phot"] == 1.0


def test_box_rejects_bad_bounds():
    with pytest.raises(ValueError):
        Box(dict(v_phot=(13000.0, 9000.0)))


def line_problem():
    """A straight line y = a + b x with known errors: the answer and its covariance
    are textbook least squares."""
    x = np.linspace(-1, 1, 30)
    err = 0.1 + 0.05 * (x + 1)
    y = 0.3 + 1.7 * x + np.random.default_rng(0).normal(0, err)
    A = np.c_[np.ones_like(x), x] / err[:, None]
    cov = np.linalg.inv(A.T @ A)
    best = cov @ A.T @ (y / err)
    resid = lambda p: (p["a"] + p["b"] * jnp.asarray(x) - jnp.asarray(y)) / jnp.asarray(err)
    return resid, best, cov


def test_fit_lbfgs_finds_least_squares_answer():
    resid, best, _ = line_problem()
    box = Box(dict(a=(-5.0, 5.0), b=(-5.0, 5.0)))
    r = fit_lbfgs(lambda p: jnp.sum(resid(p) ** 2), box, {}, dict(a=0.0, b=0.0), tol=1e-14)
    assert np.allclose([r["params"]["a"], r["params"]["b"]], best, atol=1e-5)
    assert len(r["trace"]) == r["runs"] and r["trace"][-1][0] <= r["wall_s"]
    assert r["cpu_s"] > 0


def test_fit_lbfgs_time_limit_and_saving():
    """A time limit stops the fit and keeps the best point; save sees every run."""
    resid, best, _ = line_problem()
    box = Box(dict(a=(-5.0, 5.0), b=(-5.0, 5.0)))
    chi2 = lambda p: jnp.sum(resid(p) ** 2)
    saved = []
    r = fit_lbfgs(chi2, box, {}, dict(a=0.0, b=0.0), max_seconds=0.0, save=saved.append)
    assert r["runs"] == 0 and r["message"].startswith("stopped")
    r = fit_lbfgs(chi2, box, {}, dict(a=0.0, b=0.0), tol=1e-14, save=saved.append,
                  log=lambda line: None)
    assert len(saved) > r["runs"] and saved[-1]["chi2"] == r["chi2"]
    assert r["chi2"] == min(c for _, c in r["trace"])


def test_laplace_matches_least_squares_covariance():
    resid, best, cov = line_problem()
    box = Box(dict(a=(-5.0, 5.0), b=(-5.0, 5.0)))
    r = laplace(resid, box, {}, dict(a=best[0], b=best[1]))
    assert np.allclose(r["cov"], cov, rtol=1e-10)
    assert not r["at_edge"].any()


def test_laplace_fix_gives_conditional_covariance():
    """Holding b fixed leaves a with the variance of a given b: 1 / (A^T A)_aa."""
    resid, best, cov = line_problem()
    box = Box(dict(a=(-5.0, 5.0), b=(-5.0, 5.0)))
    r = laplace(resid, box, {}, dict(a=best[0], b=best[1]), fix=["b"])
    assert r["sigma"][0] ** 2 == pytest.approx(1.0 / np.linalg.inv(cov)[0, 0], rel=1e-10)
    assert r["sigma"][1] == 0.0 and list(r["fixed"]) == [False, True]
    with pytest.raises(ValueError):
        laplace(resid, box, {}, dict(a=best[0], b=best[1]), fix=["c"])


def test_laplace_flags_parameters_at_a_bound():
    resid, best, _ = line_problem()
    box = Box(dict(a=(best[0], 5.0), b=(-5.0, 5.0)))
    assert list(laplace(resid, box, {}, dict(a=best[0], b=best[1]))["at_edge"]) == [True, False]


def test_numpyro_model_log_density(params, lam):
    """The model's log density is the Gaussian log likelihood (flat priors add a
    constant), and its gradient is finite."""
    numpyro = pytest.importorskip("numpyro")
    from numpyro.infer.util import log_density

    box = Box(dict(log_tau=(-1.0, 2.0), v_phot=(9000.0, 13000.0)))
    fixed = {k: v for k, v in params.items() if k not in box.names}
    flux = spectrum(params, lam, SI2)
    err = 0.01 * jnp.ones_like(flux)
    args = (lam, flux + 0.01, err, SI2, box, fixed)
    sample = dict(log_tau=params["log_tau"], v_phot=params["v_phot"])
    ld, _ = log_density(numpyro_model, args, {}, sample)
    gauss = jnp.sum(-0.5 * 1.0 - jnp.log(err) - 0.5 * jnp.log(2 * jnp.pi))  # every residual is 1 sigma
    prior = -jnp.log(3.0) - jnp.log(4000.0)
    assert float(ld) == pytest.approx(float(gauss + prior), rel=1e-10)
    g = jax.grad(lambda s: log_density(numpyro_model, args, {}, s)[0])(sample)
    assert all(np.isfinite(float(v)) for v in g.values())


# ---------------------------------------------------------------- warp: free or solved

WARP = dict(a0=1.3, a1=-0.8, a2=2.1)


def warped_data(params, lam):
    """A noise-free unflattened Si II spectrum with a known warp, and 1% errors."""
    flux = spectrum({**params, **WARP}, lam, SI2, flatten=False, source="dilute")
    return flux, 0.01 * flux


def test_solve_warp_recovers_known_terms(params, lam):
    flux, err = warped_data(params, lam)
    bare = spectrum(params, lam, SI2, flatten=False, source="dilute")
    assert np.allclose(np.asarray(solve_warp(bare, lam, flux, err)), list(WARP.values()), rtol=1e-10)


def test_free_warp_residuals_are_plain_residuals(params, lam):
    flux, err = warped_data(params, lam)
    p = {**params, "a0": 1.0, "a1": 0.0, "a2": 0.0}
    r = spectrum_residuals(lam, flux, err, SI2, source="dilute")(p)  # default: free, as SYNAPPS
    plain = (spectrum(p, lam, SI2, flatten=False, source="dilute") - flux) / err
    assert np.allclose(r, plain, rtol=0, atol=1e-12)


def test_solved_warp_residuals(params, lam):
    """At the true physical parameters the solved warp fits exactly; elsewhere the
    solved chi-squared is never above the chi-squared with any one warp."""
    flux, err = warped_data(params, lam)
    solve = spectrum_residuals(lam, flux, err, SI2, warp="solve", source="dilute")
    assert float(jnp.max(jnp.abs(solve(params)))) < 1e-8
    assert warp_terms(params, lam, flux, err, SI2, source="dilute") == pytest.approx(WARP, rel=1e-10)
    off = {**params, "v_phot": 11500.0}
    free = spectrum_residuals(lam, flux, err, SI2, warp="free", source="dilute")
    assert float(jnp.sum(solve(off) ** 2)) < float(jnp.sum(free({**off, **WARP}) ** 2))


def test_solved_warp_gradient_matches_finite_difference(params, lam):
    flux, err = warped_data(params, lam)
    solve = spectrum_residuals(lam, flux, err, SI2, warp="solve", source="dilute")
    chi2 = lambda v: jnp.sum(solve({**params, "v_phot": v}) ** 2)
    v, h = 11300.0, 0.01  # chi2 wiggles on the beam spacing: a 1 km/s step is too coarse
    fd = (chi2(v + h) - chi2(v - h)) / (2 * h)
    assert float(jax.grad(chi2)(v)) == pytest.approx(float(fd), rel=1e-5)


def test_warp_option_checks(params, lam):
    flux, err = warped_data(params, lam)
    with pytest.raises(ValueError):
        spectrum_residuals(lam, flux, err, SI2, warp="fitted")
    with pytest.raises(ValueError):
        spectrum_residuals(lam, flux, err, SI2, warp="solve", flatten=True)
