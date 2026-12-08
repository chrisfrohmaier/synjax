"""Physical constants and unit conventions (tutorial section 1).

Units used everywhere in synjax:
    speeds and "distances"   km/s   (homologous expansion: r = v t)
    wavelengths              angstroms
    temperatures             kelvin
    energies                 eV
Note that SYN++ control files use 1000 km/s and 1000 K instead.
"""
C = 299792.458        # speed of light, km/s
K_EV = 8.617333e-5    # Boltzmann constant, eV/K
HC_OVER_K = 1.43877735e8  # hc/k in angstrom kelvin

# Width (km/s) of the sigmoids that stand in for SYN++'s hard edges: v_min, v_max,
# the photosphere, and the start of each ray in the source function. Narrower is
# closer to SYN++; below about 25 km/s the beam spacing shows through as bumps in
# the gradient. 50 km/s biases fitted v_min by +65 (Si II) and -5 (Fe II) km/s
# against a sharp SYN++ (docs/PLAN.md, build order 5).
EDGE_WIDTH = 50.0

# Speed (km/s) at which each ion's log_tau gives its reference line's optical depth,
# shared by every ion, as SYN++'s opacity.v_ref (10.0 in its template control file).
# A fixed setting, not a fitted parameter.
V_REF = 10000.0
