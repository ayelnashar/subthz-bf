"""
evaluate.py
===============================================================================
Rate, power, relative cost and the joint metric; ensemble crossover thresholds.

Noise normalization (two experiments):
  'fixed' : equal-SNR control. Unit-magnitude LoS entries, total transmit power
            1, noise variance 10^(-SNR_ref/10) per subband. Bandwidth and
            carrier then change hardware power only.
  'link'  : physical link at range d: noise variance relative to the received
            per-element power, kT0 B NF / (P_tot G_e G_r (lambda/4 pi d)^2 10^(-gamma d/10)),
            with P_tot = N P_out. Bandwidth raises noise; carrier raises path
            and gas loss; the same aperture rule (N elements) applies in every band.

Metric: Omega = R / (P_total * cost_rel), R the achievable sum rate (Gaussian
inputs, distortion-aware SINDR). K* is the smallest K in a contiguous grid at
which the MEAN digital Omega over channel draws exceeds the mean hybrid Omega;
the paired whole-curve bootstrap gives its confidence interval and
win_probability(K) is the share of draws in which digital leads.
"""

import numpy as np

from .physics import C0, gaseous_attenuation_db_per_km
from .channel import user_population
from .precoders import (per_antenna_scale, sindr, sindr_batch, equal_power_batch,
                        per_antenna_scale_batch, sus_select, digital_precoder)
from .hardware import power_breakdown, relative_cost, band_impairments, P_OUT_DBM

SNR_REF_DB = 25.0
LINK = dict(d_m=100.0, g_elem_dbi=5.0, g_rx_dbi=27.0, nf_db=10.0, T0=290.0)


# --------------------------------------------------------------------------- channels (vectorized)
def pop_arrays(pop):
    P = max(len(p) for p in pop)
    ang = np.zeros((len(pop), P)); amp = np.zeros((len(pop), P), dtype=complex); tau = np.zeros((len(pop), P))
    for k, paths in enumerate(pop):
        for i, p in enumerate(paths):
            ang[k, i] = p["angle"]; tau[k, i] = p.get("delay_s", 0.0)
            amp[k, i] = 10 ** (-p["loss_db"] / 20) * np.exp(1j * p.get("phase", 0.0))
    return ang, amp, tau


def channel_tensor(pa, K, N, freqs, fc_hz, range_m=None):
    """H[f, k, n] for the first K users at each frequency (spacing fixed at fc).

    range_m=None: plane waves. Otherwise spherical waves: path p of user k leaves
    from a (virtual) source at distance R_p = range_m + c0 tau_p along theta_p,
    and element n (at x_n = n d from element 0) sees the exact distance
    r_pn = sqrt(R_p^2 + x_n^2 - 2 R_p x_n sin theta_p). The far-field limit equals
    the plane-wave model exactly."""
    ang, amp, tau = (a[:K] for a in pa)
    n = np.arange(N)
    d = C0 / fc_hz / 2
    f = np.atleast_1d(freqs)[:, None, None]
    g = amp[None] * np.exp(-1j * 2 * np.pi * (f - fc_hz) * tau[None])                   # F,K,P
    if range_m is None:
        ph = np.exp(1j * 2 * np.pi * d * f[..., None] / C0 * np.sin(ang)[None, :, :, None] * n)  # F,K,P,N
    else:
        Rp = (range_m + C0 * tau)[..., None]                                             # K,P,1
        x = n * d
        r = np.sqrt(Rp ** 2 + x ** 2 - 2 * Rp * x * np.sin(ang)[..., None])              # K,P,N
        ph = np.exp(-1j * 2 * np.pi * f[..., None] / C0 * (r - Rp)[None])                 # F,K,P,N
    return np.einsum("fkp,fkpn->fkn", g, ph)


def noise_var(fc_hz, bw_hz, N, mode="fixed", snr_ref_db=SNR_REF_DB, link=None, p_out_dbm=P_OUT_DBM):
    if mode == "fixed":
        return 10 ** (-snr_ref_db / 10)
    L = dict(LINK); L.update(link or {})
    lam = C0 / fc_hz
    p_tot = N * 10 ** ((p_out_dbm - 30) / 10)
    pl = (lam / (4 * np.pi * L["d_m"])) ** 2 * 10 ** (-gaseous_attenuation_db_per_km(fc_hz / 1e9) * L["d_m"] / 1e4)
    gain = 10 ** ((L["g_elem_dbi"] + L["g_rx_dbi"]) / 10)
    n0 = 1.380649e-23 * L["T0"] * bw_hz * 10 ** (L["nf_db"] / 10)
    return n0 / (p_tot * gain * pl)


def midpoints(fc_hz, bw_hz, n_sub):
    return fc_hz + bw_hz * ((np.arange(n_sub) + 0.5) / n_sub - 0.5)


# --------------------------------------------------------------------------- one evaluation
def draw_cache(pa, K, N, fc_hz, bw_hz, n_sub, range_m=None):
    Hc = channel_tensor(pa, K, N, [fc_hz], fc_hz, range_m)[0]
    Hf = channel_tensor(pa, K, N, midpoints(fc_hz, bw_hz, n_sub), fc_hz, range_m) if n_sub > 1 else None
    return Hc, Hf


def link_range(mode, link=None):
    """Range for spherical-wave channels: the link-budget experiment only."""
    if mode != "link":
        return None
    L = dict(LINK); L.update(link or {})
    return L["d_m"]


# --------------------------------------------------------------------------- scheduling
DIGITAL_PREFIXES = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)


def precode_served(arch, H, served, noise_var=1e-2):
    """Precoder of `arch` for a given served set (original user indices)."""
    if arch.kind == "digital":
        F, B, _ = digital_precoder(H[served], arch.N, reg=getattr(arch, "reg", 0.0))
        return F, B, list(served)
    if arch.kind == "analog":
        return arch.precode(H, noise_var, served=served)
    return arch.precode(H, noise_var, served=list(served))


def drive_factor(W):
    """Mean of sqrt(N p_n) over elements: class-AB PA DC power relative to all
    elements at their nominal output (p_n = 1/N)."""
    N = W.shape[-2]
    p = np.sum(np.abs(W) ** 2, axis=-1)
    if p.ndim > 1:
        p = p.mean(axis=0)
    return float(np.mean(np.sqrt(np.clip(N * p, 0.0, None))))


def schedule(arch, Hc, nv, kap, imp, bw_hz, sched="omega", consts=None, cost=None):
    """Served set, precoder and carrier SE.

    sched='all'  : baseline policies (analog best beam; hybrids SUS up to N_RF;
                   digital strict ZF to every offered user).
    sched='omega': analog selects its beam and user jointly. Each other array
                   serves the prefix of its semi-orthogonal
                   (SUS) user ordering that maximizes its own metric Omega at the
                   carrier, with the prefix limited by its chain count (digital:
                   prefixes from DIGITAL_PREFIXES plus all users).
    """
    def carrier(F, B, served):
        Bs, _ = per_antenna_scale(F, B)
        se = float(np.sum(np.log2(1 + sindr(Hc, F, Bs, served, nv, **kap))))
        return se, Bs
    if arch.kind == "analog" or sched == "all":
        F, B, served = arch.precode(Hc, nv)
        se, Bs = carrier(F, B, served)
        return F, Bs, served, se
    K = Hc.shape[0]
    cmax = min(arch.n_rf if arch.kind != "digital" else K, K)
    order = sus_select(Hc, cmax)
    if arch.kind == "digital":
        cands = sorted({c for c in DIGITAL_PREFIXES if c < len(order)} | {len(order)})
    else:
        cands = range(1, len(order) + 1)
    best = None
    cr = relative_cost(arch, cost)
    for c in cands:
        F, B, served = precode_served(arch, Hc, order[:c], nv)
        se, Bs = carrier(F, B, served)
        pw = power_breakdown(arch, bw_hz, len(served), imp, consts, drive=drive_factor(F @ Bs))["total"]
        om = bw_hz * se / (pw * cr)
        if best is None or om > best[0]:
            best = (om, F, Bs, served, se)
    return best[1], best[2], best[3], best[4]


def evaluate(arch, pa, K, bw_hz, n_sub=1, mode="fixed", imp=None, consts=None, cost=None,
             snr_ref_db=SNR_REF_DB, link=None, distortion=True, spatial=True, sched="omega",
             cache=None, served=None):
    """Achievable sum rate, power, relative cost and Omega for one architecture.

    distortion : include transmit impairments in the SINDR.
    spatial    : full spatial covariance of the PA distortion (False: diagonal
                 approximation, kept for comparison only).
    sched      : 'omega' (matched, metric-maximizing SUS prefix) or 'all'.
    cache      : optional (Hc_full [Kmax, N], Hf_full [n_sub, Kmax, N]) for the draw.
    served     : force a served set (used by the blockage study).
    """
    N, fc = arch.N, arch.fc
    imp = band_impairments(fc, bw_hz) if imp is None else imp
    kap = {}
    if distortion:
        kap = dict(k_el2=imp["k_el2"], k_ch2=imp["k_ch2"], k_pn2=imp["k_pn2"])
        kap.update(pam=imp["pam"], diagonal_pa=not spatial)
    p_out_dbm = (consts or {}).get("P_OUT_DBM", P_OUT_DBM)
    nv = noise_var(fc, bw_hz, N, mode, snr_ref_db, link, p_out_dbm)
    rng_m = link_range(mode, link)
    Hc = cache[0][:K] if cache is not None else channel_tensor(pa, K, N, [fc], fc, rng_m)[0]
    if served is None:
        F, Bs, served, se = schedule(arch, Hc, nv, kap, imp, bw_hz, sched, consts, cost)
    else:
        F, B, served = precode_served(arch, Hc, served, nv)
        Bs, _ = per_antenna_scale(F, B)
        se = float(np.sum(np.log2(1 + sindr(Hc, F, Bs, served, nv, **kap))))
    drive = drive_factor(F @ Bs)
    if n_sub > 1:
        Hf = cache[1][:, :K] if cache is not None else channel_tensor(pa, K, N, midpoints(fc, bw_hz, n_sub), fc, rng_m)
        Hs = Hf[:, served]
        if arch.kind == "digital":
            reg = getattr(arch, "reg", 0.0)
            G = Hs.conj()
            Gh = G.conj().transpose(0, 2, 1)
            gram = G @ Gh
            if reg > 0:
                Bb = Gh @ np.linalg.inv(gram + reg * np.eye(len(served)))
            elif np.max(np.linalg.cond(gram)) < 1e10:
                # right pseudo-inverse G^H (G G^H)^-1 = pinv(G) for full row rank
                Bb = Gh @ np.linalg.inv(gram)
            else:
                Bb = np.linalg.pinv(G)
            Fb = None
        elif arch.kind == "analog":
            Fb, Bb = F, np.broadcast_to(Bs, (n_sub,) + Bs.shape).copy()
        else:
            Fb = F
            Bb = np.linalg.pinv(Hs.conj() @ F)
        Bb = equal_power_batch(Fb, Bb) if arch.kind != "analog" else Bb
        Bb = per_antenna_scale_batch(Fb, Bb)
        se = float(np.mean(np.sum(np.log2(1 + sindr_batch(Hs, Fb, Bb, nv, **kap)), axis=1)))
        drive = drive_factor(Bb if Fb is None else Fb @ Bb)
    S = len(served)
    pw = power_breakdown(arch, bw_hz, S, imp, consts, drive=drive)
    cr = relative_cost(arch, cost)
    rate = bw_hz * se
    return dict(se=se, rate=rate, power=pw, cost=cr, omega=rate / (pw["total"] * cr), streams=S,
                drive=drive, served=list(served))


# --------------------------------------------------------------------------- ensembles
def omega_curves(arch_h, arch_d, K_grid, bw_hz, draws=50, seed0=1000, n_sub=1, k_pop=None, **kw):
    """Paired Omega curves [draw, K] for hybrid and digital on nested populations."""
    K_grid = np.asarray(K_grid)
    k_pop = int(K_grid.max()) if k_pop is None else k_pop
    imp = band_impairments(arch_h.fc, bw_hz)
    h = np.empty((draws, len(K_grid))); d = np.empty_like(h)
    for s in range(draws):
        pa = pop_arrays(user_population(k_pop, seed=seed0 + s))
        for j, K in enumerate(K_grid):
            h[s, j] = evaluate(arch_h, pa, int(K), bw_hz, n_sub=n_sub, imp=imp, **kw)["omega"]
            d[s, j] = evaluate(arch_d, pa, int(K), bw_hz, n_sub=n_sub, imp=imp, **kw)["omega"]
    return h, d


def first_crossing(delta, grid):
    idx = np.flatnonzero(np.asarray(delta) > 0)
    return float(grid[idx[0]]) if idx.size else np.inf


def kstar_summary(h, d, grid, n_boot=2000, seed=7, conf=0.95):
    """K* of mean Omega, paired whole-curve bootstrap CI, per-draw K*, win probability."""
    grid = np.asarray(grid)
    delta = d - h
    n = len(delta)
    k_mean = first_crossing(delta.mean(0), grid)
    rng = np.random.default_rng(seed)
    boot = np.array([first_crossing(delta[rng.integers(0, n, n)].mean(0), grid) for _ in range(n_boot)])
    lo, hi = np.quantile(boot, [(1 - conf) / 2, 1 - (1 - conf) / 2], method="inverted_cdf")
    per_draw = np.array([first_crossing(x, grid) for x in delta])
    win = np.mean(delta > 0, axis=0)
    fin = per_draw[np.isfinite(per_draw)]
    q = lambda x: float(np.quantile(per_draw, x, method="inverted_cdf"))   # inf-aware (censored at top)
    return dict(kstar=k_mean, ci=(float(lo), float(hi)), per_draw=per_draw,
                draw_median=q(0.5), draw_q10=q(0.1), draw_q90=q(0.9),
                draw_censored=float(np.mean(~np.isfinite(per_draw))),
                win_at_kstar=float(win[list(grid).index(k_mean)]) if np.isfinite(k_mean) else None,
                win_prob=win, censored=float(np.mean(~np.isfinite(boot))),
                mean_h=h.mean(0), mean_d=d.mean(0), grid=grid)


# --------------------------------------------------------------------------- rate under blockage
def blocked_rate(arch, pa, K, bw_hz, lam=0.1, tau=1.0, policy=None, **kw):
    """Long-run achievable sum rate under LoS blockage, fixed-service protocol.

    The served set S is chosen on the clear channel and held through recovery.
    Each served user's LoS is an independent alternating-renewal process
    (stationary blocked probability p_b = lam tau / (1 + lam tau)); after each
    blockage the user is searched for t_acq (policy), and a search occupies the
    RF chains, so transmission pauses while any served user is searching.
    q = nu tau (1 - exp(-t_acq/tau)) is the per-user searching probability.
    Under independence, the long-run rate is exactly

        (1 - q)^S * sum_m Pr(m) R(m),   Pr(user blocked | not searching) = (p_b - q)/(1 - q),

    summed over all 2^S blocked/clear patterns m (exact enumeration); R(m) is the
    rate after the architecture re-steers and re-precodes the same served set on
    the reflections of the blocked users. Returns (rate, duty, clear_rate)."""
    from itertools import product
    from .availability import search_outage
    policy = arch.default_policy() if policy is None else policy
    pb = lam * tau / (1 + lam * tau)
    q = search_outage(arch.acq_time_s(policy), lam, tau)
    clear = evaluate(arch, pa, K, bw_hz, **kw)
    served = clear["served"]
    S = len(served)
    pblk = (pb - q) / (1 - q)
    ang, amp, dly = pa
    acc = 0.0
    for m in product((0, 1), repeat=S):
        prob = float(np.prod([pblk if b else 1 - pblk for b in m]))
        if prob < 1e-12:
            continue
        a2 = amp.copy()
        for u, b in zip(served, m):
            if b:
                a2[u, 0] = 0.0
        acc += prob * (clear["rate"] if not any(m) else
                       evaluate(arch, (ang, a2, dly), K, bw_hz, served=served, **kw)["rate"])
    duty = (1 - q) ** S
    return float(duty * acc), float(duty), float(clear["rate"])
