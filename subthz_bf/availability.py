"""
availability.py
===============================================================================
Annual link availability and blockage-limited rate, per architecture.

Point-to-point link (one served terminal) at carrier fc, range d:
  clear-sky margin  m = P_tot + G_e + 10log10 N + G_r - FSPL - gamma_gas d
                        - L_point - (kT0 B NF) - SNR_req                    [dB]
with P_tot = N P_out, so EIRP grows with N like the transmitter power model.
L_point is the mean pointing loss left by the architecture's tracking loop
(causal, delayed, simulated on a 0.1 ms grid; see tracked_pointing_loss_db).

Blockage: alternating renewal, clear dwell ~ Exp(1/lambda), blocked dwell ~
Exp(mean tau); blocked fraction p_b = lambda tau / (1 + lambda tau), event rate
nu = lambda / (1 + lambda tau). While blocked, the link reroutes via the best
reflection (excess loss L_NLoS) after the acquisition time t_acq of the search
policy. Search outage per unit time = nu tau (1 - exp(-t_acq / tau)) (exact for
exponential blocked dwells).

Rain: specific attenuation k R^alpha (P.838-3) over the full path, annual rain
rate exceedance from P.837-7 at the site; rain and blockage independent.

Annual unavailability
  U = (1 - p_b) Pr(A_R > m)
    + p_b Pr(A_R > m - L_NLoS)                          (reroute fails)
    + nu tau (1 - e^{-t_acq/tau}) Pr(A_R <= m - L_NLoS)  (search while reroute would work)
with Pr(A_R > a) = 1 for a < 0.
"""

import numpy as np

from .physics import C0, fspl_db, gaseous_attenuation_db_per_km
from .itu import rain_exceedance, rain_rate_for_attenuation

RH = {"Dubai": 45.0, "Kuala Lumpur": 84.0, "Frankfurt": 70.0}
AVAIL_LINK = dict(p_out_dbm=5.0, g_elem_dbi=5.0, g_rx_dbi=27.0, nf_db=10.0,
                  bw_hz=2.16e9, snr_req_db=12.0, T0=290.0)
LAMBDA_BL, TAU_BL, L_NLOS_DB = 0.1, 1.0, 8.0
SWAY_MDEG, TAU_SWAY_S, JITTER_RMS_M, TAU_JITTER_S = 3.0, 8.0, 0.02, 0.05
MEAS_STD_DEG = 0.0          # tracker angle-measurement error (0: ideal observations)


# --------------------------------------------------------------------------- tracking
def pointing_trace(d_m, T_s=30.0, dt=1e-4, seed=0):
    """Sway (OU, 3 mdeg RMS, 8 s) + mount displacement (OU, 0.02 m RMS / d, 50 ms) [rad]."""
    rng = np.random.default_rng(seed)
    n = int(T_s / dt)
    out = np.zeros(n)
    for sig, tau in ((np.deg2rad(SWAY_MDEG / 1000), TAU_SWAY_S), (JITTER_RMS_M / d_m, TAU_JITTER_S)):
        a = np.exp(-dt / tau); b = sig * np.sqrt(1 - a * a)
        z = rng.normal(size=n) * b
        x = np.empty(n); x[0] = rng.normal() * sig
        for i in range(1, n):
            x[i] = a * x[i - 1] + z[i]
        out += x
    return out


def track(theta, dt, loop_hz, update_s, meas_std=0.0, seed=1):
    """Causal first-order tracker: one measurement per update period, applied
    from the next update on (one-period delay); estimate held in between."""
    rng = np.random.default_rng(seed)
    step = max(1, int(round(update_s / dt)))
    alpha = 1 - np.exp(-2 * np.pi * loop_hz * update_s)
    est, pending = 0.0, 0.0
    res = np.empty_like(theta)
    for i in range(len(theta)):
        if i % step == 0:
            est += alpha * (pending - est)
            pending = theta[i] + meas_std * rng.normal()
        res[i] = theta[i] - est
    return res


def mean_pointing_loss_db(residual, N, fc_hz):
    """Mean of |AF(err)/N|^2 in dB for a half-wavelength ULA."""
    u = np.pi * np.sin(residual)
    with np.errstate(invalid="ignore", divide="ignore"):
        af = np.where(np.abs(u) < 1e-12, 1.0, np.sin(N * u / 2) / (N * np.sin(u / 2)))
    return float(-10 * np.log10(np.mean(af ** 2)))


def tracked_pointing_loss_db(arch, d_m, T_s=30.0, dt=1e-4, seed=0, tracked=True, meas_std_deg=None):
    """Mean pointing loss [dB] and RMS residual [rad] at range d_m."""
    th = pointing_trace(d_m, T_s, dt, seed)
    if tracked:
        upd = 1e-3 * (4 if arch.n_rf_chains < 4 else 1)
        ms = MEAS_STD_DEG if meas_std_deg is None else meas_std_deg
        th = track(th, dt, arch.tracking_loop_hz(), upd, meas_std=np.deg2rad(ms))
    return mean_pointing_loss_db(th, arch.N, arch.fc), float(np.std(th))


# --------------------------------------------------------------------------- link budget
def clear_margin_db(N, fc_hz, d_m, site, pointing_loss_db=0.0, link=None):
    L = dict(AVAIL_LINK); L.update(link or {})
    p_tot = L["p_out_dbm"] + 10 * np.log10(N)
    g_t = L["g_elem_dbi"] + 10 * np.log10(N)
    gas = gaseous_attenuation_db_per_km(fc_hz / 1e9, RH_percent=RH[site]) * d_m / 1e3
    noise = 10 * np.log10(1.380649e-23 * L["T0"] * L["bw_hz"] * 1e3) + L["nf_db"]
    snr = p_tot + g_t + L["g_rx_dbi"] - fspl_db(fc_hz, d_m) - gas - pointing_loss_db - noise
    return float(snr - L["snr_req_db"])


def p_rain_exceeds(site, fc_hz, d_m, a_db):
    """Pr(A_R > a): 1 for a < 0 (no margin), probability of any rain for a = 0."""
    if a_db < 0:
        return 1.0
    if a_db == 0:
        return rain_exceedance(site, 0.0)
    return min(1.0, rain_exceedance(site, rain_rate_for_attenuation(fc_hz / 1e9, a_db, d_m / 1e3)))


# --------------------------------------------------------------------------- availability
def search_outage(t_acq, lam=LAMBDA_BL, tau=TAU_BL):
    return lam / (1 + lam * tau) * tau * (1 - np.exp(-t_acq / tau))


def annual_availability(arch, d_m, site, policy=None, lam=LAMBDA_BL, tau=TAU_BL,
                        l_nlos_db=L_NLOS_DB, pointing_loss_db=None, link=None):
    policy = arch.default_policy() if policy is None else policy
    if pointing_loss_db is None:
        pointing_loss_db, _ = tracked_pointing_loss_db(arch, d_m)
    m = clear_margin_db(arch.N, arch.fc, d_m, site, pointing_loss_db, link)
    pb = lam * tau / (1 + lam * tau)
    p_clear_out = p_rain_exceeds(site, arch.fc, d_m, m)
    p_reroute_out = p_rain_exceeds(site, arch.fc, d_m, m - l_nlos_db)
    t_acq = arch.acq_time_s(policy)
    srch = search_outage(t_acq, lam, tau) * (1 - p_reroute_out)
    U = (1 - pb) * p_clear_out + pb * p_reroute_out + srch
    return dict(availability=1 - U, margin_db=m, p_b=pb, rain_clear=(1 - pb) * p_clear_out,
                reroute_fail=pb * p_reroute_out, search=srch, t_acq=t_acq, policy=policy,
                pointing_loss_db=pointing_loss_db)


def recovered_fraction(t_acq, tau=TAU_BL):
    """Fraction of blocked TIME served after re-acquisition: E[(T - t)+]/E[T] = exp(-t/tau)."""
    return float(np.exp(-t_acq / tau))


def reroute_breakpoint_m(arch, site, l_nlos_db=L_NLOS_DB, lo=50.0, hi=3000.0, meas_std_deg=None):
    """Range at which the clear-sky margin (with range-dependent tracked pointing
    loss) equals the reflection loss: m(d) = L_NLoS, by bisection."""
    f = lambda d: clear_margin_db(arch.N, arch.fc, d, site,
                                  tracked_pointing_loss_db(arch, d, meas_std_deg=meas_std_deg)[0]) - l_nlos_db
    a, b = lo, hi
    for _ in range(40):
        mid = 0.5 * (a + b)
        if f(mid) > 0: a = mid
        else: b = mid
    return 0.5 * (a + b)
