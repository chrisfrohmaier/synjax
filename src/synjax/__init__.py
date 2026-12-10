"""synjax: a differentiable SYN++ supernova spectrum model in JAX.

Each module matches a section of notebooks/01_spectrum_from_scratch.ipynb.
"""
import jax

jax.config.update("jax_enable_x64", True)  # double precision throughout

from .constants import C, K_EV, EDGE_WIDTH, V_REF                # noqa: E402
from .blackbody import planck, shifted_planck        # noqa: E402
from .geometry import doppler_factor, resonance_point, dilution  # noqa: E402
from .opacity import (Ion, make_ion, combine_ions, SI2_PLACEHOLDER, relative_strength,  # noqa: E402
                      line_taus, tau_profile)
from .transfer import beam_grid, photosphere_light, trace_beam, spectrum, warp, synpp_units  # noqa: E402
from .inference import (sse_loss, Box, fit_lbfgs, laplace, numpyro_model, solve_warp,  # noqa: E402
                        spectrum_residuals, warp_terms)
from .atomic import load_ion, load_ions, read_lines, read_refs, line_window  # noqa: E402
from .binning import Bins, make_bins, binned_taus  # noqa: E402
from .source import radial_grid, interp_radial, Rays, make_rays, source_function  # noqa: E402

__all__ = ["C", "K_EV", "EDGE_WIDTH", "V_REF", "planck", "shifted_planck", "doppler_factor", "resonance_point",
           "dilution", "Ion", "make_ion", "combine_ions", "SI2_PLACEHOLDER", "relative_strength", "line_taus",
           "tau_profile", "beam_grid", "photosphere_light", "trace_beam", "spectrum", "warp",
           "synpp_units", "sse_loss", "Box", "fit_lbfgs", "laplace", "numpyro_model", "solve_warp", "spectrum_residuals", "warp_terms",
           "load_ion", "load_ions", "read_lines", "read_refs", "line_window", "Bins", "make_bins",
           "binned_taus", "radial_grid", "interp_radial", "Rays", "make_rays",
           "source_function"]
