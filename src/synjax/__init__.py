"""synjax: a differentiable SYN++ supernova spectrum model in JAX.

Each module matches a section of notebooks/01_spectrum_from_scratch.ipynb.
"""
import jax

jax.config.update("jax_enable_x64", True)  # double precision throughout

from .constants import C, K_EV                       # noqa: E402
from .blackbody import planck, shifted_planck        # noqa: E402
from .geometry import doppler_factor, resonance_point, dilution  # noqa: E402
from .opacity import SI2, SI2_REF, line_taus, tau_profile  # noqa: E402
from .transfer import beam_grid, photosphere_light, trace_beam, spectrum  # noqa: E402
from .inference import sse_loss                      # noqa: E402

__all__ = ["C", "K_EV", "planck", "shifted_planck", "doppler_factor", "resonance_point",
           "dilution", "SI2", "SI2_REF", "line_taus", "tau_profile", "beam_grid",
           "photosphere_light", "trace_beam", "spectrum", "sse_loss"]
