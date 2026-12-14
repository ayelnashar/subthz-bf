"""
channel.py
===============================================================================
Geometric multipath channel for the architecture study.

Each user has a LoS path and n_nlos specular reflections. Every path carries
  * an angle of departure (reflections drawn around the user's own LoS angle),
  * an excess loss (reflections: 8, 13, 18 dB +/- 2 dB, first-order wall
    reflections at sub-THz),
  * a uniformly random propagation phase, and
  * an excess delay (reflections only), which makes the channel frequency
    selective in the wideband evaluation.

Users are a NESTED random population: user k has the same geometry whatever
the number of served users K, so adding users does not relocate the others.
Element spacing is fixed at the carrier half-wavelength by default; evaluating
at f != fc then scales every steering phase by f/fc (beam squint).

The model is a parametric far-field channel, not a measured sub-THz channel.
"""

import numpy as np

from .physics import C0

NLOS_LOSS_DB = (8.0, 13.0, 18.0)
NLOS_LOSS_JITTER_DB = 2.0
NLOS_SPREAD_DEG = 35.0
NLOS_DELAY_NS = (2.0, 30.0)


def make_paths(theta_los_deg=0.0, n_nlos=2, rng=None,
               angular_spread_deg=NLOS_SPREAD_DEG, delay_ns=NLOS_DELAY_NS):
    """Paths of one user: list of dicts (angle [rad], loss_db, phase, delay_s)."""
    rng = np.random.default_rng() if rng is None else rng
    paths = [dict(angle=np.deg2rad(theta_los_deg), loss_db=0.0,
                  phase=rng.uniform(0, 2 * np.pi), delay_s=0.0, kind="LoS")]
    for i in range(n_nlos):
        ang = np.clip(theta_los_deg + rng.uniform(-angular_spread_deg, angular_spread_deg), -80, 80)
        loss = NLOS_LOSS_DB[min(i, len(NLOS_LOSS_DB) - 1)] + rng.uniform(-1, 1) * NLOS_LOSS_JITTER_DB
        paths.append(dict(angle=np.deg2rad(ang), loss_db=float(loss),
                          phase=rng.uniform(0, 2 * np.pi),
                          delay_s=rng.uniform(*delay_ns) * 1e-9, kind=f"NLoS{i+1}"))
    return paths


def user_population(k_max, seed=0, span_deg=45.0, n_nlos=2, channel="two_reflection"):
    """Nested population: user k's geometry does not depend on how many are served.

    channel: "two_reflection" (default model of the paper) or a key of CLUSTER_MODELS."""
    rng = np.random.default_rng(seed)
    if channel == "two_reflection":
        return [make_paths(theta_los_deg=rng.uniform(-span_deg, span_deg), n_nlos=n_nlos, rng=rng)
                for _ in range(k_max)]
    prm = CLUSTER_MODELS[channel]
    return [make_clustered_paths(rng.uniform(-span_deg, span_deg), rng, **prm) for _ in range(k_max)]


# Clustered sub-THz channel (sensitivity study). Cluster statistics from NYU 142 GHz measurements:
# spatial clusters N_c = 1 + Poisson(lam_c) and cluster power P_i / P_0 = exp(-i / b) (urban microcell,
# Ju and Rappaport, GLOBECOM 2021); subpaths per cluster M = 1 + discrete-exponential(mu_s) with
# normal angular offsets of standard deviation sigma_deg and exponential intra-cluster delays of mean
# rho_ns (indoor 140 GHz, Ju et al., IEEE JSAC 2021). Power is split equally among the subpaths of a
# cluster. Cluster 0 holds the LoS ray; its total power is 1, as for the LoS path of the default model.
CLUSTER_MODELS = {
    "los": dict(lam_c=0.69, b=0.03, mu_s=1.4, sigma_deg=4.3, rho_ns=1.1),
    "rich": dict(lam_c=1.82, b=0.81, mu_s=1.2, sigma_deg=4.0, rho_ns=2.7),
}
CLUSTER_SPAN_DEG = 60.0


def _discrete_exp(rng, mean):
    """Geometric count on {0, 1, ...} with the given mean."""
    return int(rng.geometric(1.0 / (1.0 + mean)) - 1) if mean > 0 else 0


def make_clustered_paths(theta_los_deg, rng, lam_c, b, mu_s, sigma_deg, rho_ns,
                         span_deg=CLUSTER_SPAN_DEG, delay_ns=NLOS_DELAY_NS):
    n_c = 1 + rng.poisson(lam_c)
    paths = []
    for i in range(n_c):
        centre = theta_los_deg if i == 0 else rng.uniform(-span_deg, span_deg)
        p_cluster = np.exp(-i / b)
        m = 1 + _discrete_exp(rng, mu_s)
        t0 = 0.0 if i == 0 else rng.uniform(*delay_ns) * 1e-9
        for j in range(m):
            off = 0.0 if j == 0 else rng.normal(0.0, sigma_deg)
            ang = float(np.clip(centre + off, -80, 80))
            tau = t0 + (0.0 if j == 0 else rng.exponential(rho_ns) * 1e-9)
            paths.append(dict(angle=np.deg2rad(ang), loss_db=float(-10 * np.log10(p_cluster / m)),
                              phase=rng.uniform(0, 2 * np.pi), delay_s=tau,
                              kind="LoS" if (i == 0 and j == 0) else f"C{i}S{j}"))
    return paths


def channel_matrix(paths, N, f_hz, active_mask=None, d_spacing=None, fc_hz=None):
    """h = sum_p g_p exp(j phi_p) exp(-j 2 pi (f - fc) tau_p) a(theta_p, f).

    d_spacing defaults to the half-wavelength at fc_hz (or at f_hz if fc_hz is
    None). Conjugation convention: received signal y = vdot(h, w) = h^H w.
    """
    fc = f_hz if fc_hz is None else fc_hz
    d = (C0 / fc) / 2.0 if d_spacing is None else d_spacing
    n = np.arange(N)
    if active_mask is None:
        active_mask = [True] * len(paths)
    h = np.zeros(N, dtype=complex)
    for p, on in zip(paths, active_mask):
        if not on:
            continue
        g = 10 ** (-p["loss_db"] / 20.0) * np.exp(1j * p.get("phase", 0.0))
        g *= np.exp(-1j * 2 * np.pi * (f_hz - fc) * p.get("delay_s", 0.0))
        h += g * np.exp(1j * 2 * np.pi * d * f_hz / C0 * np.sin(p["angle"]) * n)
    return h


def channels(pop, K, N, f_hz, fc_hz=None, active_masks=None):
    """(K, N) channel matrix of the first K users of a population."""
    return np.array([channel_matrix(pop[k], N, f_hz, fc_hz=fc_hz,
                                    active_mask=None if active_masks is None else active_masks[k])
                     for k in range(K)])


def strongest_surviving_path(paths, active_mask):
    """Index of the lowest-loss path still active (for reroute), or None."""
    best_i, best_loss = None, np.inf
    for i, (p, a) in enumerate(zip(paths, active_mask)):
        if a and p["loss_db"] < best_loss:
            best_i, best_loss = i, p["loss_db"]
    return best_i


def fraunhofer_distance_m(N, fc_hz):
    """2 D^2 / lambda for a half-wavelength ULA of N elements."""
    lam = C0 / fc_hz
    D = (N - 1) * lam / 2
    return 2 * D ** 2 / lam
