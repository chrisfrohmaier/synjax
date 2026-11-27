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
