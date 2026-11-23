"""NumPy port of SYN++ (ES libes: Grid, Opacity, Source, Spectrum) for one ion.

Follows ES_Synow_*.cc line by line. With the defaults it matches SYN++'s own
output for the Si II test to 4e-5. It is slow and has no gradients; it exists to
find where synjax and SYN++ differ. Switches turn SYN++'s features off:
  doppler   "synpp": z = c (1 - lam0/lam_obs)   "synjax": z = c (1 - lam_obs/lam0)
  source    "full":  angle integral with Doppler-shifted photosphere and bluer lines
            "W":     S = W(v) * B(lam_line), no line-line interaction
            "W_obs": S = W(v) * B(lam_obs), exactly as synjax
            "J":     angle integral with Doppler-shifted photosphere, no bluer lines
  phot_shift  True: photosphere light Doppler shifted (B(lam*shift) shift^3); False: B(lam_obs)
  cube      True: line emission times zs^3 (I_nu/nu^3 invariant); False: no factor
Units as SYN++: 1000 km/s, 1000 K, angstroms.
"""
import numpy as np

C = 299.792


def bb(wl, t):
    owl = 50994.364 / wl / t
    return owl**3 * (np.exp(2.82143937212) - 1.0) / np.expm1(2.82143937212 * owl)


def run(lines_wl, lines_str, out_wl, *, log_tau, v_min, v_max, aux, v_phot, t_phot, v_ref,
        v_outer=40.0, v_outer_max=40.0, bin_width=0.3, v_size=100, mu_size=10, p_size=60,
        doppler="synpp", source="full", phot_shift=True, cube=True, log_tau_min=-7.0):
    # Grid
    min_wl = out_wl.min() / (1 + 3 * v_outer_max / C)
    max_wl = out_wl.max() * (1 + 1 * v_outer_max / C)
    v_step = (v_outer - v_phot) / (v_size - 1)
    v = v_phot + np.arange(v_size) * v_step
    v[-1] = v_outer
    # Opacity: radial profile, then lines summed into log-spaced bins
    prof = np.where((v >= v_min) & (v <= v_max), 10**log_tau * np.exp((v_ref - v) / aux), 0.0)
    factor = 1 + bin_width / C
    nb = int(np.log(max_wl / min_wl) / np.log(factor)) + 2
    edges = min_wl * factor ** np.arange(nb + 1)
    ok = (lines_wl >= min_wl) & (lines_wl < max_wl)
    idx = np.searchsorted(edges, lines_wl[ok], side="right") - 1
    strength = np.bincount(idx, weights=lines_str[ok], minlength=nb)
    tau_all = strength[:, None] * prof[None, :]
    keep = (tau_all >= 10**log_tau_min).any(axis=1)
    wl = 0.5 * (edges[:-1] + edges[1:])[keep]
    tau = tau_all[keep]
    nw = len(wl)

    def interp(arr_row, vv):
        il = ((vv - v_phot) / v_step).astype(int)
        il = np.clip(il, 0, v_size - 2)
        cl = (v[il + 1] - vv) / v_step
        return cl * arr_row[il] + (1 - cl) * arr_row[il + 1]

    # Source
    src = np.zeros((nw, v_size))
    if source in ("W", "W_obs"):
        W = 0.5 * (1 - np.sqrt(np.clip(1 - (v_phot / v) ** 2, 0, None)))
        src = W[None, :] * bb(wl, t_phot)[:, None]
    else:
        mu_crit = np.where(np.arange(v_size) > 0, np.sqrt(np.clip(1 - v_phot**2 / v**2, 0, None)), 0.0)
        k = np.arange(mu_size)
        d1 = (1 - mu_crit) / mu_size
        mu1 = (1 - 0.5 * d1)[:, None] - k[None, :] * d1[:, None]
        d2 = (mu_crit + 1) / mu_size
        mu2 = (mu_crit - 0.5 * d2)[:, None] - k[None, :] * d2[:, None]
        V = v[:, None]
        sh1 = 1 / (1 + (V * mu1 - np.sqrt(V**2 * (mu1**2 - 1) + v_phot**2)) / C)
        sh2 = 1 / (1 + (V * mu2 + np.sqrt(V**2 * (mu2**2 - 1) + v_outer**2)) / C)
        mu = np.concatenate([mu1, mu2], 1)
        dmu = np.concatenate([np.repeat(d1[:, None], mu_size, 1), np.repeat(d2[:, None], mu_size, 1)], 1)
        sh = np.concatenate([sh1, sh2], 1)
        phot = np.concatenate([np.ones_like(mu1), np.zeros_like(mu2)], 1)
        for iw in range(nw):
            if phot_shift:
                I = phot * bb(wl[iw] * sh, t_phot) * sh**3
            else:
                I = phot * bb(wl[iw], t_phot)
            start = np.searchsorted(wl, wl[iw] * sh, side="right")  # per (v, mu)
            for ib in (range(start.min(), iw) if source == "full" else []):
                act = start <= ib
                d = (wl[iw] / wl[ib] - 1) * C
                vd = np.sqrt(V**2 + d**2 - 2 * V * d * mu)
                et = np.exp(-interp(tau[ib], vd))
                ss = interp(src[ib], vd)
                I = np.where(act, I * et + ss * (1 - et) * (wl[ib] / wl[iw]) ** 3, I)
            src[iw] = 0.5 * (I * dmu).sum(1)

    # Spectrum
    p_step = v_phot / p_size
    p_outer = int(np.ceil((v_outer - 0.5 * p_step) / p_step))
    p = 0.5 * p_step + np.arange(p_outer) * p_step
    max_s = 1 + np.sqrt(v_outer**2 - p**2) / C
    min_s = np.where(np.arange(p_outer) < p_size, 1 + np.sqrt(np.clip(v_phot**2 - p**2, 0, None)) / C, 1 / max_s)
    on = np.arange(p_outer) < p_size
    lo = out_wl[:, None]
    if phot_shift:
        I = np.where(on, bb(lo * min_s, t_phot) * min_s**3, 0.0)
    else:
        I = np.where(on, bb(lo, t_phot) * np.ones_like(min_s), 0.0)
    ref = (I * p * p_step).sum(1)
    for ib in range(nw):
        if doppler == "synpp":
            zs = wl[ib] / lo                          # 1 + |z|/c on the blue side
            z = (1 - zs) * C
        else:
            z = -(1 - lo / wl[ib]) * C                # SYN++ sign: negative towards observer
            zs = 1 - z / C
        act = (zs >= min_s) & (zs <= max_s)
        vv = np.sqrt(z**2 + p**2)
        et = np.exp(-interp(tau[ib], vv))
        ss = interp(src[ib], vv)
        if source == "W_obs":  # synjax: S = W(v) B(lam_obs)
            ss = interp(src[ib], vv) / bb(wl[ib], t_phot) * bb(lo, t_phot)
        emit = ss * (1 - et) * (zs**3 if cube else 1.0)
        I = np.where(act, I * et + emit, I)
    return (I * p * p_step).sum(1) / ref
