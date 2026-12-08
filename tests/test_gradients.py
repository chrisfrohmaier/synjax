"""JAX gradients must agree with finite differences, for every parameter."""
import jax
import pytest

from synjax import SI2_PLACEHOLDER as SI2, spectrum, sse_loss

# Central-difference steps, small next to each parameter's scale.
STEPS = {"log_tau": 1e-4, "t_exc": 1.0, "v_min": 1.0, "v_max": 1.0,
         "v_e": 1.0, "v_phot": 1.0, "t_phot": 1.0}


@pytest.fixture(params=["full", "dilute"])
def loss_and_grads(request, params, lam):
    # Perturb the target so no gradient is zero by symmetry.
    source = request.param
    target = spectrum({**params, "log_tau": 0.45, "v_e": 2100.0}, lam, SI2, source=source)
    loss = jax.jit(lambda p: sse_loss(p, lam, SI2, target, source=source))
    return loss, jax.grad(loss)(params)


@pytest.mark.parametrize("key", sorted(STEPS))
def test_grad_matches_finite_difference(params, loss_and_grads, key):
    loss, grads = loss_and_grads
    h = STEPS[key]
    fd = (loss({**params, key: params[key] + h}) - loss({**params, key: params[key] - h})) / (2 * h)
    assert abs(float(grads[key]) - float(fd)) < 0.02 * abs(float(fd)) + 1e-12, key


def test_t_phot_gradient_is_small(params, loss_and_grads):
    """T_phot matters only through the Doppler shift between the photosphere's light
    and the gas's emission, so its effect is small but not zero (as in SYN++)."""
    loss, grads = loss_and_grads
    scaled = {k: abs(float(grads[k])) * params[k] for k in ["v_phot", "t_phot"]}
    assert 0 < scaled["t_phot"] < 0.1 * scaled["v_phot"]


def test_v_min_gradient_smooth_at_default_edge_width(params, lam):
    """Narrow soft edges let the beam spacing show through as bumps in the gradient.
    At the default width, on a detached shell, the gradient in v_min should follow a
    smooth trend across a 240 km/s scan to within 1%."""
    import jax.numpy as jnp
    import numpy as np
    detached = {**params, "v_min": 13000.0}
    target = spectrum({**detached, "log_tau": 0.45}, lam, SI2)
    grad = jax.jit(jax.grad(lambda vm: sse_loss({**detached, "v_min": vm}, lam, SI2, target)))
    vms = np.arange(12880.0, 13120.1, 8.0)
    g = np.array([float(grad(jnp.asarray(vm))) for vm in vms])
    wiggle = np.std(g - np.polyval(np.polyfit(vms, g, 3), vms)) / np.std(g)
    assert wiggle < 0.01, wiggle


def test_two_ion_and_warp_gradients_match_finite_difference(params, lam):
    """Every entry of every per-ion parameter, and the warping polynomial, for Si II with
    a detached Ca II shell, unflattened, binned."""
    import jax.numpy as jnp
    import numpy as np
    from synjax import combine_ions, make_bins
    from test_ions import CA2, two_ion_params
    both = combine_ions([SI2, CA2])
    bins = make_bins(both)
    lam = jnp.linspace(3500.0, 9000.0, 120)
    p = two_ion_params(params, a0=1.1, a1=-0.8, a2=0.5)
    target = spectrum({**p, "log_tau": p["log_tau"] - 0.05, "v_e": p["v_e"] + 100.0, "a1": -0.7},
                      lam, both, bins=bins, flatten=False)
    loss = jax.jit(lambda q: jnp.sum((spectrum(q, lam, both, bins=bins, flatten=False) - target) ** 2))
    grads = jax.grad(loss)(p)
    steps = {**STEPS, "a0": 1e-5, "a1": 1e-5, "a2": 1e-5}
    for key, h in steps.items():
        for k in range(np.size(p[key])):
            dp = h * (np.arange(np.size(p[key])) == k) if np.ndim(p[key]) else h
            fd = (loss({**p, key: p[key] + dp}) - loss({**p, key: p[key] - dp})) / (2 * h)
            g = float(grads[key][k]) if np.ndim(p[key]) else float(grads[key])
            assert abs(g - float(fd)) < 0.02 * abs(float(fd)) + 1e-9, (key, k, g, float(fd))
