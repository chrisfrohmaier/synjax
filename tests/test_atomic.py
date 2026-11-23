"""Loading atomic data: decoding ES line files, choosing lines, padding."""
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits

from synjax import SI2_PLACEHOLDER, make_ion, relative_strength, spectrum
from synjax.atomic import decode_lines, find_es_data, line_window, load_ion

HC_EV = 6.62619e-27 * 2.997924562e10 / 1.602e-12


def encode(lam, gf, e_low):
    """Pack lines as ES does (the inverse of decode_lines)."""
    i_wl = np.round(np.log(lam / 10.0) / np.log(1 + 1 / 2e6)).astype(np.int64)
    i_gf = np.round(1000 * np.log10(gf) + 16384).astype(np.int64)
    i_el = np.round(1000 * np.log10(e_low / HC_EV) + 16384).astype(np.int64)
    return i_wl | (i_el << 32) | (i_gf << 48)


@pytest.fixture
def es_dir(tmp_path):
    """A small fake ES data folder: four lines of ion 1401 and a refs.dat."""
    lam = np.array([6348.86, 4000.0, 9000.0, 5057.4])
    gf = np.array([1.98, 1.0, 1.0, 1e-6])
    e_low = np.array([8.12, 8.12, 8.12, 10.06])
    (tmp_path / "lines").mkdir()
    col = fits.Column(name="basic", format="1K", array=encode(lam, gf, e_low))
    fits.BinTableHDU.from_columns([col]).writeto(tmp_path / "lines" / "line.kurucz.1401.fits")
    (tmp_path / "refs.dat").write_text("1401 6347.1088867  1.9815270   8.1312284\n")
    return tmp_path, lam, gf, e_low


def test_decode_round_trip(es_dir):
    _, lam, gf, e_low = es_dir
    lam2, gf2, e2 = decode_lines(encode(lam, gf, e_low))
    assert np.allclose(lam2, lam, rtol=1e-6)     # wavelength step is 5e-7
    assert np.allclose(gf2, gf, rtol=2e-3)       # gf and energy steps are 0.001 dex
    assert np.allclose(e2, e_low, rtol=2e-3)


def test_load_ion_window_and_strength_cut(es_dir):
    d, *_ = es_dir
    ion = load_ion(1401, 3500.0, 7500.0, data_dir=d)
    # 9000 A is outside the window (up to 8501 A); the 5057 A line is far too weak.
    assert ion.lam0.shape == (2,)
    assert np.allclose(np.asarray(ion.lam0), [4000.0, 6348.86], rtol=1e-6), "sorted blue to red"
    assert np.allclose(np.asarray(ion.ref), [6347.1088867, np.log10(1.9815270), 8.1312284])
    lo, hi = line_window(3500.0, 7500.0)
    assert 2490 < lo < 2510 and 8490 < hi < 8510


def test_padding_changes_nothing(params, lam):
    padded = make_ion(SI2_PLACEHOLDER.lam0, SI2_PLACEHOLDER.log_gf, SI2_PLACEHOLDER.e_low,
                      SI2_PLACEHOLDER.ref, n_pad=12)
    assert padded.lam0.shape == (12,) and float(padded.mask.sum()) == 8
    assert float(relative_strength(padded, 10000.0)[8:].sum()) == 0.0
    diff = spectrum(params, lam, padded) - spectrum(params, lam, SI2_PLACEHOLDER)
    assert float(jnp.abs(diff).max()) < 1e-12


def test_make_ion_rejects_overflow():
    with pytest.raises(ValueError):
        make_ion([1.0, 2.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0, 0.0], n_pad=1)


def _have_es_data():
    try:
        find_es_data()
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _have_es_data(), reason="SYN++ atomic data not installed")
def test_real_si2_strengths():
    """Si II from SYN++'s own files: the 6355 doublet and the 5041/5056 pair."""
    ion = load_ion(1401, 3500.0, 7500.0)
    s = np.asarray(relative_strength(ion, 10000.0))
    lam = np.asarray(ion.lam0)
    near = lambda w: s[np.argmin(np.abs(lam - w))]
    assert near(6348.86) == pytest.approx(1.014, abs=0.002)  # air ref, vacuum line, E_low differs
    assert near(6373.13) == pytest.approx(0.513, abs=0.002)
    assert near(5057.39) == pytest.approx(0.168, abs=0.002)
