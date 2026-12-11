"""Fitting: free parameters in a box, a quick best fit, error bars, and a NumPyro model.

Defaults copy SYNAPPS. Options that go beyond it are off unless asked for by name,
and each is listed in docs/PLAN.md under "Fitting options beyond SYNAPPS".

Every free parameter has a lower and upper bound. Box maps the free parameters,
scalars or one entry per ion, to one vector u in the unit box [0, 1]^n, so that an
optimiser sees numbers of the same size whatever their units. The prior is flat
inside the box.

fit_lbfgs finds the best fit with L-BFGS-B and exact gradients. laplace turns the
curvature of chi-squared at the best fit into a covariance (the Laplace, or
Gauss-Newton, approximation). numpyro_model writes the same problem for NumPyro,
for sampling with NUTS.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np

from .transfer import WARP_PIVOT, spectrum

WARP_TERMS = ("a0", "a1", "a2")
WARP_MODES = ("free", "solve")


def sse_loss(params, lam, ion, flux_obs, **kwargs):
    """Sum of squared differences between model and observed flux."""
    return jnp.sum((spectrum(params, lam, ion, **kwargs) - flux_obs) ** 2)


def solve_warp(model, lam, flux, error):
    """Warping-polynomial terms that best fit flux, given the spectrum before warping.

    The warped model is model (a0 + a1 x + a2 x^2) with x = lam / 6500 - 1, so for a
    fixed model chi-squared is a quadratic in a0, a1, a2, and its minimum follows
    from three linear equations (weighted least squares). Differentiable.
    Returns (a0, a1, a2) as a JAX array.
    """
    x = lam / WARP_PIVOT - 1.0
    A = (model / error)[:, None] * jnp.stack([jnp.ones_like(x), x, x * x], axis=1)
    return jnp.linalg.solve(A.T @ A, A.T @ (flux / error))


def spectrum_residuals(lam, flux, error, ion, warp="free", **spectrum_kw):
    """(model - flux) / error at each wavelength, as a function of a parameter dict,
    for fitting an unflattened spectrum (spectrum_kw must not set flatten=True).

    warp: how a0, a1, a2 are found.
        "free" (default, as SYNAPPS): they are parameters like any other, taken
            from the parameter dict, and the fit must search for them.
        "solve" (a synjax option): for each set of physical parameters, solve for
            the a0, a1, a2 that fit best (solve_warp) and ignore any in the dict.
            The fit then searches 3 fewer parameters, and no longer has to untangle
            the warp from T_phot and the depths. The solved terms are not bounded.
            With laplace, the covariance of the other parameters then includes
            the uncertainty of the warp (for a linear term this is exact).
    Use warp_terms to read off the solved terms at a best fit.
    """
    if warp not in WARP_MODES:
        raise ValueError(f"warp must be one of {WARP_MODES}")
    if spectrum_kw.pop("flatten", False):
        raise ValueError("the warp acts only on the unflattened spectrum (flatten=False)")
    L, Y, E = (jnp.asarray(a) for a in (lam, flux, error))

    def residuals(params):
        if warp == "free":
            model = spectrum(params, L, ion, flatten=False, **spectrum_kw)
        else:
            bare = spectrum({**params, "a0": 1.0, "a1": 0.0, "a2": 0.0}, L, ion,
                            flatten=False, **spectrum_kw)
            a = solve_warp(bare, L, Y, E)
            model = bare * (a[0] + (L / WARP_PIVOT - 1.0) * (a[1] + (L / WARP_PIVOT - 1.0) * a[2]))
        return (model - Y) / E

    return residuals


def warp_terms(params, lam, flux, error, ion, **spectrum_kw):
    """a0, a1, a2 (a dict) that best fit flux for these physical parameters, as
    spectrum_residuals(..., warp="solve") uses them."""
    spectrum_kw.pop("flatten", None)
    L = jnp.asarray(lam)
    bare = spectrum({**params, "a0": 1.0, "a1": 0.0, "a2": 0.0}, L, ion, flatten=False,
                    **spectrum_kw)
    a = solve_warp(bare, L, jnp.asarray(flux), jnp.asarray(error))
    return dict(zip(WARP_TERMS, (float(v) for v in a)))


class Box:
    """Free parameters and their bounds.

    bounds: {name: (lower, upper)}, each a scalar or an array with one entry per ion.
    Names keep the order given, and per-ion arrays are laid out entry by entry.
    """

    def __init__(self, bounds):
        self.names = tuple(bounds)
        self.lo = {k: np.asarray(bounds[k][0], dtype=float) for k in self.names}
        self.hi = {k: np.asarray(bounds[k][1], dtype=float) for k in self.names}
        for k in self.names:
            if self.lo[k].shape != self.hi[k].shape or np.any(self.hi[k] <= self.lo[k]):
                raise ValueError(f"{k}: bounds must have one shape and upper > lower")
        sizes = [self.lo[k].size for k in self.names]
        self.slices = dict(zip(self.names, (slice(a, a + n) for a, n in
                                            zip(np.cumsum([0] + sizes[:-1]), sizes))))
        self.size = int(sum(sizes))

    @property
    def width(self):
        """hi - lo, as one vector in the order of u."""
        return np.concatenate([(self.hi[k] - self.lo[k]).ravel() for k in self.names])

    def labels(self):
        """One label per entry of u, such as 'v_phot' or 'log_tau[3]'."""
        return [k if self.lo[k].ndim == 0 else f"{k}[{i}]"
                for k in self.names for i in range(self.lo[k].size)]

    def to_params(self, u, fixed):
        """Parameter dict: fixed, with each free parameter set from u. Works under jit."""
        p = dict(fixed)
        for k in self.names:
            p[k] = (self.lo[k] + u[self.slices[k]].reshape(self.lo[k].shape)
                    * (self.hi[k] - self.lo[k]))
        return p

    def to_unit(self, params):
        """u for the free parameters in params (a NumPy vector)."""
        return np.concatenate([((np.asarray(params[k], dtype=float) - self.lo[k])
                                / (self.hi[k] - self.lo[k])).ravel() for k in self.names])


class _OutOfTime(Exception):
    pass


def fit_lbfgs(chi2, box, fixed, start, max_runs=1000, tol=1e-9, max_seconds=None,
              save=None, log=None):
    """Best fit by L-BFGS-B inside the box.

    chi2: function of a parameter dict, built from JAX operations.
    start: parameter dict holding (at least) a value for every free parameter.
    max_runs: most evaluations of chi2 and its gradient.
    max_seconds: stop after this long (not counting compilation), keeping the best
        point found so far.
    save: function called after every evaluation with the result so far (the dict
        below), for example to write it to disk so a long fit can be stopped at any
        time without losing it.
    log: function called with one line of text per evaluation, such as print.
    Returns a dict: params (the best point evaluated), chi2, runs (evaluations),
    iterations, wall_s (seconds, not counting compilation), cpu_s (processor seconds
    over every thread, not counting compilation), compile_s, message, and trace: one
    (seconds since the start, chi2) pair per evaluation, to show how fast the fit got there.
    """
    from scipy.optimize import minimize

    value_and_grad = jax.jit(jax.value_and_grad(lambda u: chi2(box.to_params(u, fixed))))
    u0 = np.clip(box.to_unit(start), 0.0, 1.0)
    t0 = time.perf_counter()
    jax.block_until_ready(value_and_grad(jnp.asarray(u0)))  # compile
    compile_s = time.perf_counter() - t0

    trace, best = [], dict(chi2=np.inf, u=u0)

    def result(message, iterations):
        return dict(params={k: np.asarray(v) for k, v in box.to_params(best["u"], fixed).items()},
                    chi2=float(best["chi2"]), runs=len(trace), iterations=iterations,
                    wall_s=time.perf_counter() - t0, cpu_s=time.process_time() - c0,
                    compile_s=compile_s, message=message, trace=list(trace))

    def f(u):
        if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
            raise _OutOfTime
        v, g = value_and_grad(jnp.asarray(u))
        v = float(v)
        trace.append((time.perf_counter() - t0, v))
        if v < best["chi2"]:
            best.update(chi2=v, u=np.array(u))
        if log is not None:
            log(f"run {len(trace):4d}  {trace[-1][0]:8.0f} s  chi2 {v:12.2f}  best {best['chi2']:12.2f}")
        if save is not None:
            save(result("running", None))
        return v, np.asarray(g)

    t0, c0 = time.perf_counter(), time.process_time()
    try:
        r = minimize(f, u0, jac=True, method="L-BFGS-B", bounds=[(0.0, 1.0)] * box.size,
                     options=dict(maxfun=max_runs, maxiter=max_runs, ftol=tol))
        out = result(str(r.message), int(r.nit))
    except _OutOfTime:
        out = result(f"stopped: time limit of {max_seconds:.0f} s", None)
    if save is not None:
        save(out)
    return out


def laplace(residuals, box, fixed, best, edge=1e-3, fix=()):
    """Covariance of the free parameters at a best fit, from the curvature of chi-squared.

    residuals: function of a parameter dict giving (model - data) / error at each
        wavelength. chi-squared is their sum of squares.
    fix: labels (as box.labels() gives them, such as "v_min[4]") of free parameters to
        hold at their best-fit values. Use it for parameters that do not change the
        spectrum (a v_min below the photosphere, an ion too weak to see): they make
        J^T J singular and spoil the errors of the rest. The others' covariance is
        then conditional on the fixed values.
    With J the derivative of the residuals with respect to the free parameters,
    chi-squared near the best fit is a bowl with curvature 2 J^T J, and the
    posterior (flat prior) is close to a Gaussian with covariance (J^T J)^-1.
    J is built one column at a time by forward-mode differentiation, so memory
    stays at about that of one spectrum.

    Returns a dict: labels, value and sigma (one entry per free parameter), cov,
    corr, at_edge, which marks parameters within edge (in u) of a bound, where the
    Gaussian picture fails because the prior cuts the posterior, and fixed, which
    marks the parameters held (their sigma, rows and columns of cov are 0).
    """
    labels = box.labels()
    unknown = set(fix) - set(labels)
    if unknown:
        raise ValueError(f"fix: no free parameters named {sorted(unknown)}")
    held = np.array([lab in fix for lab in labels])
    keep = np.flatnonzero(~held)
    u = jnp.asarray(box.to_unit(best))
    jvp = jax.jit(lambda u, t: jax.jvp(lambda v: residuals(box.to_params(v, fixed)), (u,), (t,))[1])
    eye = np.eye(box.size)
    J = np.stack([np.asarray(jvp(u, jnp.asarray(eye[i]))) for i in keep], axis=1)
    cov_u = np.zeros((box.size, box.size))
    cov_u[np.ix_(keep, keep)] = np.linalg.pinv(J.T @ J)
    cov = cov_u * np.outer(box.width, box.width)
    sigma = np.sqrt(np.diag(cov))
    value = np.concatenate([np.asarray(best[k], dtype=float).ravel() for k in box.names])
    un = np.asarray(u)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(np.outer(sigma, sigma) > 0, cov / np.outer(sigma, sigma), 0.0)
    return dict(labels=labels, value=value, sigma=sigma, cov=cov, corr=corr,
                at_edge=(un < edge) | (un > 1 - edge), fixed=held)


def numpyro_model(lam, flux, error, ion, box, fixed, **spectrum_kw):
    """NumPyro model: flat priors inside the box, Gaussian errors on each flux point.

    Use with numpyro.infer (NUTS, or an optimiser). spectrum_kw go to spectrum.
    """
    import numpyro
    import numpyro.distributions as dist

    p = dict(fixed)
    for k in box.names:
        d = dist.Uniform(jnp.asarray(box.lo[k]), jnp.asarray(box.hi[k]))
        p[k] = numpyro.sample(k, d.to_event(box.lo[k].ndim) if box.lo[k].ndim else d)
    model = spectrum(p, lam, ion, **spectrum_kw)
    numpyro.sample("flux", dist.Normal(model, error).to_event(1), obs=flux)
