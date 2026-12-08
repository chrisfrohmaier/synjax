"""Read SYN++'s atomic data (tutorial 2).

SYN++ (ES) ships Kurucz line lists, one FITS file per ion, and a file of
reference lines, refs.dat. Ions are coded 100 Z + I, with I = 0 for the neutral
atom: 1401 is Si II, 2601 is Fe II.

Each line is packed into one 64-bit integer (see ES_LineManager.cc):
    bits  0-31  i_wl:  wavelength = 10 A * (1 + 1/2e6)**i_wl   (vacuum)
    bits 32-47  i_el:  lower-level energy = 10**((i_el - 16384) / 1000) cm^-1 * hc
    bits 48-63  i_gf:  gf = 10**((i_gf - 16384) / 1000)
refs.dat wavelengths are in air. SYN++ mixes the two, and synjax copies it, so
that optical depths match.

These functions run once, at load time, in NumPy; nothing here is traced by JAX.
"""
import os
import warnings
from pathlib import Path

import numpy as np

from .constants import C
from .opacity import combine_ions, make_ion

_LOG_STEP = np.log(1.0 + 1.0 / 2e6)   # wavelength step, as in ES
_LTTH = 0.001 * np.log(10.0)          # gf and energy step: 0.001 dex
_HC_EV = 6.62619e-27 * 2.997924562e10 / 1.602e-12  # hc in eV cm, ES's constants
_K_KK = 11.604506                     # 1 / k in 1 / (eV per 1000 K), as in ES


def find_es_data(data_dir=None):
    """Directory holding SYN++'s `lines/` and `refs.dat`.

    Tries, in order: data_dir, $SYNJAX_ES_DATA, ~/local/share/es, /usr/local/share/es.
    """
    candidates = [data_dir, os.environ.get("SYNJAX_ES_DATA"),
                  Path.home() / "local/share/es", "/usr/local/share/es"]
    for c in candidates:
        if c is not None and (Path(c) / "refs.dat").exists():
            return Path(c)
    raise FileNotFoundError("SYN++ atomic data not found. Pass data_dir or set "
                            "SYNJAX_ES_DATA to the folder holding lines/ and refs.dat.")


def decode_lines(packed):
    """Unpack ES line records. Returns wavelength (A, vacuum), gf and lower-level energy (eV)."""
    b = np.asarray(packed).astype(np.int64)
    lam = 10.0 * np.exp((b & 0xFFFFFFFF) * _LOG_STEP)
    i_el = ((b >> 32) & 0xFFFF).astype(np.int16).astype(float)
    i_gf = ((b >> 48) & 0xFFFF).astype(np.int16).astype(float)
    gf = np.exp(_LTTH * (i_gf - 16384))
    e_low = np.exp(_LTTH * (i_el - 16384)) * _HC_EV
    return lam, gf, e_low


def read_lines(ion, data_dir=None):
    """All lines of one ion from SYN++'s line list: wavelength (A), gf, E_low (eV)."""
    from astropy.io import fits

    path = find_es_data(data_dir) / "lines" / f"line.kurucz.{ion:04d}.fits"
    with warnings.catch_warnings():  # ES column names have leading spaces
        warnings.simplefilter("ignore")
        with fits.open(path) as f:
            packed = np.array(f[1].data["basic"])
    return decode_lines(packed)


def read_refs(data_dir=None):
    """Reference lines from refs.dat: {ion: (wavelength A, gf, E_low eV)}."""
    refs = {}
    for row in open(find_es_data(data_dir) / "refs.dat"):
        parts = row.split()
        if len(parts) == 4:
            refs[int(parts[0])] = tuple(float(x) for x in parts[1:])
    return refs


def line_window(lam_min, lam_max, v_outer=40000.0):
    """Range of line wavelengths that can act on lam_min..lam_max, with SYN++'s margins
    (3 v_outer to the blue, for light that later lines scatter; v_outer to the red)."""
    return lam_min / (1.0 + 3.0 * v_outer / C), lam_max * (1.0 + v_outer / C)


def load_ion(ion, lam_min, lam_max, v_outer=40000.0, min_strength=1e-4,
             t_range=(5000.0, 25000.0), n_pad=None, data_dir=None):
    """Load one ion's lines for spectra covering lam_min..lam_max (angstroms).

    Keeps lines inside line_window(...) whose optical depth, relative to the
    reference line, reaches min_strength somewhere in t_range (K). SYN++ instead
    drops lines below an absolute threshold (log_tau_min) on every run, which
    would change array shapes as parameters change; cutting once here keeps them
    fixed. The ratio at the end points of t_range bounds it inside the range.
    Returns an Ion, padded to n_pad lines if given.
    """
    lam, gf, e_low = read_lines(ion, data_dir)
    refs = read_refs(data_dir)
    if ion not in refs:
        raise KeyError(f"ion {ion} has no reference line in refs.dat")
    lam_ref, gf_ref, e_ref = refs[ion]

    lo, hi = line_window(lam_min, lam_max, v_outer)
    strength = np.max([lam * gf * np.exp(_K_KK * (e_ref - e_low) / (t / 1000.0)) / lam_ref / gf_ref
                       for t in t_range], axis=0)
    keep = (lam > lo) & (lam < hi) & (strength >= min_strength)
    if not keep.any():
        raise ValueError(f"ion {ion}: no lines between {lo:.0f} and {hi:.0f} A "
                         f"above strength {min_strength:g}")
    return make_ion(lam[keep], np.log10(gf[keep]), e_low[keep],
                    ref=[lam_ref, np.log10(gf_ref), e_ref], n_pad=n_pad)


def load_ions(ions, lam_min, lam_max, v_outer=40000.0, min_strength=1e-4,
              t_range=(5000.0, 25000.0), n_pad=None, data_dir=None):
    """Load several ions into one Ion (see load_ion), in the order given: ion k of
    the list is species k, and takes entry k of each per-ion parameter.

    min_strength: one value for all, or one per ion. The cut is relative to each
        ion's reference line, so an ion fitted with a large log_tau needs a smaller
        cut: a line of relative strength s has depth 10**log_tau * s at v_ref.
        Choosing min_strength = tau_min / 10**log_tau_max keeps every line that
        can reach depth tau_min.
    """
    cuts = np.broadcast_to(np.asarray(min_strength, dtype=float), (len(ions),))
    return combine_ions([load_ion(ion, lam_min, lam_max, v_outer, cut, t_range, data_dir=data_dir)
                         for ion, cut in zip(ions, cuts)], n_pad=n_pad)
