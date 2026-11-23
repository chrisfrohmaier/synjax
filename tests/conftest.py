import pytest
import jax.numpy as jnp


@pytest.fixture
def params():
    return dict(log_tau=0.5, t_exc=10000., v_min=11000., v_max=30000.,
                v_e=2000., v_phot=11000., t_phot=12000.)


@pytest.fixture
def lam():
    return jnp.linspace(3500, 7500, 400)
