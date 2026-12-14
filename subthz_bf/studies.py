"""
studies.py
===============================================================================
Studies behind every figure and table of the paper. Raw per-draw results
(sum SE and stream count per architecture and K) are kept so that hardware and
cost assumptions can be re-priced without recomputing channels.
"""

import numpy as np
from scipy.integrate import quad

from .channel import user_population
from .arrays import AnalogArray, HybridArray, SubarrayHybridArray, DigitalArray, make_architectures
from .evaluate import pop_arrays, evaluate, kstar_summary, blocked_rate, draw_cache, link_range
from .hardware import band_impairments, power_breakdown, relative_cost, BANDS, COST
from .availability import annual_availability, tracked_pointing_loss_db, clear_margin_db, recovered_fraction

N_DEFAULT = 256
N_SUB_WB = 128
BANDS_REP = [(28e9, 0.8e9), (140e9, 5e9), (300e9, 10e9)]


def _archs(N, fc, n_rf):
    return dict(analog=AnalogArray(N, fc), subarray=SubarrayHybridArray(N, fc, n_rf=n_rf),
                hybrid=HybridArray(N, fc, n_rf=n_rf), digital=DigitalArray(N, fc))


# --------------------------------------------------------------------------- raw ensembles
_DIG_CACHE = {}


def raw_ensemble(fc, bw, n_rf, K_grid, draws=50, seed0=1000, n_sub=1, N=N_DEFAULT,
                 kinds=("hybrid", "digital"), zero_delay=False, imp=None, mode="fixed",
                 sched="omega", spatial=True, channel="two_reflection", **kw):
    """se, S (streams) and drive arrays [draw, K] per architecture.

    The digital array does not depend on n_rf, so its results are cached across
    studies that share band, bandwidth, draws, grid and settings."""
    K_grid = np.asarray(K_grid)
    can_cache = imp is None and not kw and channel == "two_reflection"
    A = _archs(N, fc, n_rf)
    imp = band_impairments(fc, bw) if imp is None else imp
    rng_m = link_range(mode, kw.get("link"))
    se = {k: np.zeros((draws, len(K_grid))) for k in kinds}
    S = {k: np.zeros((draws, len(K_grid)), dtype=int) for k in kinds}
    dr = {k: np.zeros((draws, len(K_grid))) for k in kinds}
    for s in range(draws):
        pa = pop_arrays(user_population(int(K_grid.max()), seed=seed0 + s, channel=channel))
        if zero_delay:
            pa = (pa[0], pa[1], np.zeros_like(pa[2]))
        cache = draw_cache(pa, int(K_grid.max()), N, fc, bw, n_sub, rng_m)
        for j, K in enumerate(K_grid):
            for k in kinds:
                key = (fc, bw, N, seed0 + s, int(K), n_sub, zero_delay, mode, sched, spatial, int(K_grid.max()))
                if can_cache and k == "digital" and key in _DIG_CACHE:
                    r = _DIG_CACHE[key]
                else:
                    r = evaluate(A[k], pa, int(K), bw, n_sub=n_sub, imp=imp, cache=cache, mode=mode,
                                 sched=sched, spatial=spatial, **kw)
                    r = dict(se=r["se"], streams=r["streams"], drive=r["drive"])
                    if can_cache and k == "digital":
                        _DIG_CACHE[key] = r
                se[k][s, j], S[k][s, j], dr[k][s, j] = r["se"], r["streams"], r["drive"]
    return dict(se=se, S=S, drive=dr, K=K_grid, fc=fc, bw=bw, n_rf=n_rf, N=N, imp=imp)


def omega_from_raw(raw, kind, consts=None, cost=None):
    """Re-price stored rates (served sets as chosen at the nominal constants)."""
    A = _archs(raw["N"], raw["fc"], raw["n_rf"])[kind]
    se, S, dr = raw["se"][kind], raw["S"][kind], raw["drive"][kind]
    om = np.zeros_like(se); pw = np.zeros_like(se)
    cr = relative_cost(A, cost)
    for (i, j), v in np.ndenumerate(se):
        P = power_breakdown(A, raw["bw"], int(S[i, j]), raw["imp"], consts, drive=dr[i, j])["total"]
        pw[i, j] = P
        om[i, j] = raw["bw"] * v / (P * cr)
    return om, pw, cr


def kstar_from_raw(raw, consts=None, cost=None, vs="hybrid", n_boot=2000):
    h, _, _ = omega_from_raw(raw, vs, consts, cost)
    d, _, _ = omega_from_raw(raw, "digital", consts, cost)
    return kstar_summary(h, d, raw["K"], n_boot=n_boot)


# --------------------------------------------------------------------------- sensitivity
TORNADO = [
    ("DAC energy per sample", dict(consts=dict(E_DAC_FLOOR=2e-12)), dict(consts=dict(E_DAC_FLOOR=8e-12))),
    ("PA output power", dict(consts=dict(P_OUT_DBM=2.0)), dict(consts=dict(P_OUT_DBM=8.0))),
    ("per-chain RF power", dict(consts=dict(P_CHAIN=0.10)), dict(consts=dict(P_CHAIN=0.40))),
    ("per-element distribution power", dict(consts=dict(P_ELEM=0.05)), dict(consts=dict(P_ELEM=0.20))),
    ("phase-shifter power", dict(consts=dict(P_PS=0.01)), dict(consts=dict(P_PS=0.04))),
    ("energy per MAC", dict(consts=dict(E_MAC=0.15e-12)), dict(consts=dict(E_MAC=0.6e-12))),
    ("PA efficiency", dict(consts=dict(PAE_SCALE=0.5)), dict(consts=dict(PAE_SCALE=2.0))),
    ("RF-chain cost", dict(cost=dict(chain=1.25)), dict(cost=dict(chain=5.0))),
    ("phase-shifter cost", dict(cost=dict(ps=0.025)), dict(cost=dict(ps=0.10))),
]


def tornado(raw):
    base = kstar_from_raw(raw, n_boot=500)
    out = {}
    for name, lo, hi in TORNADO:
        out[name] = (kstar_from_raw(raw, n_boot=500, **lo), kstar_from_raw(raw, n_boot=500, **hi))
    return base, out


def cost_ratio_curve(raw, ratios=(0.625, 1.25, 2.5, 5.0, 10.0)):
    return [(r, kstar_from_raw(raw, cost=dict(chain=r * COST["pa"]), n_boot=1000)) for r in ratios]


# --------------------------------------------------------------------------- energy per bit
def energy_vs_load(fc=140e9, bw=10e9, n_rf=8, K_max=32, loads=(0.1, 0.25, 0.5, 0.75, 1.0),
                   draws=30, N=N_DEFAULT):
    """Energy per bit [nJ/bit]; every architecture keeps all its chains active."""
    A = _archs(N, fc, n_rf); imp = band_impairments(fc, bw)
    out = {k: [] for k in A}
    for L in loads:
        K = max(1, int(round(L * K_max)))
        acc = {k: [] for k in A}
        for s in range(draws):
            pa = pop_arrays(user_population(K_max, seed=2000 + s))
            for k, a in A.items():
                r = evaluate(a, pa, K, bw, imp=imp)
                acc[k].append(r["power"]["total"] / r["rate"] * 1e9)
        for k in A:
            out[k].append(float(np.mean(acc[k])))
    return dict(loads=list(loads), eb=out)


# --------------------------------------------------------------------------- wideband
def retention(fc=300e9, n_rf=8, K=8, bws=(1e9, 5e9, 10e9, 20e9), draws=20, n_sub=N_SUB_WB,
              zero_delay=False, N=N_DEFAULT):
    """Mean wideband SE / carrier-only SE, same channel, per architecture."""
    A = _archs(N, fc, n_rf)
    res = {k: [] for k in A}; se20 = {k: [] for k in A}
    for bw in bws:
        imp = band_impairments(fc, bw)
        acc = {k: [] for k in A}
        for s in range(draws):
            pa = pop_arrays(user_population(K, seed=3000 + s))
            if zero_delay:
                pa = (pa[0], pa[1], np.zeros_like(pa[2]))
            for k, a in A.items():
                w = evaluate(a, pa, K, bw, n_sub=n_sub, imp=imp)["se"]
                c = evaluate(a, pa, K, bw, n_sub=1, imp=imp)["se"]
                acc[k].append((w, c))
        for k in A:
            w, c = np.array(acc[k]).T
            res[k].append(float(np.mean(w) / np.mean(c)))
            if bw == bws[-1]:
                se20[k] = (float(np.mean(w)), float(np.mean(c)))
    return dict(bws=list(bws), retention=res, se_last=se20)


def squint_scalar_db(N=1024, fc=300e9, bw=20e9, theta_deg=40.0):
    """Eq. (5) by adaptive quadrature."""
    th = np.deg2rad(theta_deg); beta = bw / fc
    f = lambda x: (np.sinc(N * 0.5 * x * np.sin(th)) / np.sinc(0.5 * x * np.sin(th))) ** 2
    return float(10 * np.log10(quad(f, -beta / 2, beta / 2, epsabs=1e-12, limit=2000)[0] / beta))


# --------------------------------------------------------------------------- availability
def availability_vs_range(d_list, sites=("Dubai", "Kuala Lumpur", "Frankfurt"), fc=140e9, N=N_DEFAULT,
                          n_rf=8, policies=None, lam=0.1, tau=1.0, l_nlos=8.0):
    A = _archs(N, fc, n_rf)
    pol = policies or {k: [a.default_policy()] + (["hierarchical"] if k != "digital" else []) for k, a in A.items()}
    pl = {(k, d): tracked_pointing_loss_db(a, d)[0] for k, a in A.items() for d in d_list}
    out = {}
    for site in sites:
        for k, a in A.items():
            for p in pol[k]:
                out[(site, k, p)] = [annual_availability(a, d, site, p, lam, tau, l_nlos, pl[(k, d)])["availability"]
                                     for d in d_list]
    return out


def blocked_rates(fc=140e9, bw=5e9, n_rf=8, K=8, draws=20, lam=0.1, tau=1.0, N=N_DEFAULT):
    A = _archs(N, fc, n_rf); imp = band_impairments(fc, bw)
    out = {}
    for k, a in A.items():
        for p in ([a.default_policy()] + (["hierarchical"] if k != "digital" else [])):
            clear, blk = [], []
            for s in range(draws):
                pa = pop_arrays(user_population(K, seed=4000 + s))
                r, duty, c = blocked_rate(a, pa, K, bw, lam, tau, p, imp=imp)
                clear.append(c); blk.append(r)
            out[(k, p)] = (float(np.mean(clear)), float(np.mean(blk)))
    return out


# --------------------------------------------------------------------------- added studies (v1.1)
def ps_surface(raws, pps=(0.0, 0.005, 0.010, 0.020, 0.040), vs="hybrid"):
    """K* versus active phase-shifter power for each N_RF (re-priced, fixed schedules)."""
    return {nrf: [(p, kstar_from_raw(raw, consts=dict(P_PS=p), vs=vs, n_boot=500)) for p in pps]
            for nrf, raw in raws.items()}


def wb_local_convergence(fc=300e9, bw=20e9, n_rf=8, K_win=(24, 40), n_subs=(128, 512), draws=20):
    """Local check of the per-subband K* around its crossing for several subband counts.
    Valid when the full-grid crossing lies inside K_win."""
    Kg = np.arange(K_win[0], K_win[1] + 1)
    out = {}
    for n in n_subs:
        raw = raw_ensemble(fc, bw, n_rf, Kg, draws=draws, n_sub=n)
        s = kstar_from_raw(raw, n_boot=1000)
        out[n] = dict(k=s["kstar"], ci=s["ci"],
                      se_h=float(raw["se"]["hybrid"].mean()), se_d=float(raw["se"]["digital"].mean()))
    return out


def breakpoints(fc=140e9, N=N_DEFAULT, n_rf=8, sites=("Dubai", "Kuala Lumpur", "Frankfurt"), l_list=(8.0, 12.0)):
    """Reroute breakpoints m(d) = L_NLoS per site, architecture and reflection loss [m]."""
    from .availability import reroute_breakpoint_m
    A = _archs(N, fc, n_rf)
    return {(site, k, L): reroute_breakpoint_m(a, site, L) for site in sites for L in l_list
            for k, a in A.items() if k in ("analog", "hybrid")}


def pa_validation(N=256, fc=300e9, T=40000, seed=0):
    """Received PA distortion: waveform Monte Carlo versus the spatial model and the
    diagonal approximation, for representative precoders [dB ratios]."""
    from .evaluate import channel_tensor, precode_served
    from .precoders import per_antenna_scale, sus_select
    from .distortion import pa_distortion_cov
    from .hardware import band
    b = band(fc); imp = band_impairments(fc, 10e9); pam = imp["pam"]
    ibo, p, am = pam["ibo0"], b["rapp_p"], b["k_ampm_deg"]

    def amp(x):
        r = np.abs(x)
        a = r / (1 + r ** (2 * p)) ** (1 / (2 * p))
        return a * np.exp(1j * (np.angle(x) + np.deg2rad(am) * r ** 2 / (1 + r ** 2)))
    A = _archs(N, fc, 4)
    pa = pop_arrays(user_population(64, seed=7)); H = channel_tensor(pa, 64, N, [fc], fc)[0]
    rng = np.random.default_rng(seed); out = {}
    for k, K in (("analog", 8), ("subarray", 8), ("hybrid", 8), ("digital", 4), ("digital", 16), ("digital", 64)):
        a = A[k]
        served = [0] if k == "analog" else sus_select(H, a.n_rf if k != "digital" else K)
        F, B, sv = precode_served(a, H, served); B, _ = per_antenna_scale(F, B); W = F @ B
        S = W.shape[1]
        s = (rng.normal(size=(S, T)) + 1j * rng.normal(size=(S, T))) / np.sqrt(2)
        x = W @ s
        sc = np.sqrt(N) * 10 ** (-ibo / 20)
        y = amp(x * sc) / sc
        g = np.sum(np.conj(x) * y, axis=1) / np.sum(np.abs(x) ** 2, axis=1)
        d = (y - g[:, None] * x) / g[:, None]
        Hs = H[sv]
        emp = np.mean(np.abs(Hs.conj() @ d) ** 2, axis=1).mean()
        Ce = pa_distortion_cov(W @ W.conj().T, pam)
        mod = np.real(np.sum((Hs.conj() @ Ce) * Hs, axis=1)).mean()
        dia = np.real(np.sum((Hs.conj() @ np.diag(np.diag(Ce))) * Hs, axis=1)).mean()
        out[f"{k} S={S}"] = dict(model_db=float(10 * np.log10(emp / mod)), diagonal_db=float(10 * np.log10(emp / dia)))
    return out
