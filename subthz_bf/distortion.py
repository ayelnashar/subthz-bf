"""
distortion.py
===============================================================================
Transmit-impairment terms entering the distortion-aware SINR (precoders.sindr).

Each term is a normalized distortion power kappa^2 (distortion / signal power):
  PA   : Rapp AM-AM (+ Saleh-form AM-PM) on a Gaussian (multi-stream/OFDM-like)
         signal at input back-off IBO; kappa^2 = 1/SDR after the best linear gain
         (Bussgang). Generated per element but SPATIALLY CORRELATED: for PA inputs
         with correlation rho, the distortion cross-correlation is
         rho * (a1 |rho|^2 + a2 |rho|^4 + a3 |rho|^6), a1+a2+a3 = 1, fitted by Monte
         Carlo for each band's PA (pa_spatial_model). A single beam therefore
         radiates its distortion coherently with the signal.
  IQ   : image-rejection ratio after calibration; kappa^2 = 1/IRR. Per chain.
  PN   : residual phase error of a common LO after a carrier-recovery loop of
         bandwidth f_pll, integrated to B/2 over L(f) = max(L50k (f/50k)^-2, Lfloor).
         Common to all chains (beamformed like the signal).
  DAC  : quantization with b bits on a signal with peak-to-average ratio PAPR:
         SQNR = 6.02 b + 4.77 - PAPR [dB]. Per chain.

Oscillator: one 10 GHz reference (-119.5 dBc/Hz at 50 kHz, -155 dBc/Hz floor)
multiplied to the carrier, i.e. +20 log10(fc / 10 GHz) on both. This gives
-110.5/-96.6/-90.0 dBc/Hz at 50 kHz for 28/140/300 GHz.

DAC resolution rule: the smallest integer b for which quantization raises the
other impairments' distortion by at most 0.5 dB (kappa_Q^2 <= 0.122 kappa_other^2).
All values here are model assumptions unless a source is named in the paper.
"""

import numpy as np
from scipy.optimize import minimize

REF_HZ = 10e9
L50K_REF_DBC = -119.5
LFLOOR_REF_DBC = -155.0
F_PLL_HZ = 1e6
IRR_DB = 30.0
PAPR_DB = 10.0
QUANT_BUDGET = 10 ** (0.5 / 10) - 1          # 0.122: <= 0.5 dB degradation


def pa_distortion(ibo_db, rapp_p, k_ampm_deg=0.0, n=200000, seed=1):
    """(kappa_PA^2, OBO_dB) for a Gaussian input through a Rapp PA (Vsat = 1)."""
    rng = np.random.default_rng(seed)
    x = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    x *= 10 ** (-ibo_db / 20)
    r = np.abs(x)
    a = r / (1 + r ** (2 * rapp_p)) ** (1 / (2 * rapp_p))
    phi = np.deg2rad(k_ampm_deg) * r ** 2 / (1 + r ** 2)
    y = a * np.exp(1j * (np.angle(x) + phi))
    g = np.vdot(x, y) / np.vdot(x, x)                     # Bussgang gain
    d = y - g * x
    k2 = np.mean(np.abs(d) ** 2) / np.mean(np.abs(g * x) ** 2)
    obo = -10 * np.log10(np.mean(np.abs(y) ** 2))
    return float(k2), float(obo)


_PA_SPATIAL = {}


def pa_spatial_model(ibo_db, rapp_p, k_ampm_deg=0.0, n=200000, seed=2):
    """Spatial PA-distortion model for one band (cached).

    a     : coefficients of the distortion cross-correlation
            g(rho) = rho (a1 |rho|^2 + a2 |rho|^4 + a3 |rho|^6), a1 + a2 + a3 = 1,
            least-squares fit to a Monte Carlo of two Gaussian inputs with
            correlation |rho| in [0, 1] through the PA at the nominal IBO.
    ibo, k2 : kappa_PA^2 versus input back-off (nominal IBO .. +40 dB), used to
            give each element the distortion of its actual drive level.
    """
    key = (round(ibo_db, 6), round(rapp_p, 6), round(k_ampm_deg, 6), n, seed)
    if key in _PA_SPATIAL:
        return _PA_SPATIAL[key]
    rng = np.random.default_rng(seed)
    z1 = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    z2 = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    s0 = 10 ** (-ibo_db / 20)

    def amp(x):
        r = np.abs(x)
        a = r / (1 + r ** (2 * rapp_p)) ** (1 / (2 * rapp_p))
        return a * np.exp(1j * (np.angle(x) + np.deg2rad(k_ampm_deg) * r ** 2 / (1 + r ** 2)))

    x1 = s0 * z1; y1 = amp(x1)
    gb = np.vdot(x1, y1) / np.vdot(x1, x1); d1 = y1 - gb * x1; e1 = np.vdot(d1, d1).real
    rg = np.linspace(0, 1, 21); g = []
    for r in rg:
        x2 = s0 * (r * z1 + np.sqrt(max(0.0, 1 - r * r)) * z2)
        d2 = amp(x2) - gb * x2
        g.append((np.vdot(d2, d1) / e1).real)
    g = np.array(g)
    # Each basis kernel is PSD by the Schur product theorem.
    X = np.column_stack((rg**3, rg**5, rg**7))
    fit = minimize(lambda a: np.sum((X @ a - g)**2), [1., 0., 0.],
                   jac=lambda a: 2 * X.T @ (X @ a - g), method="SLSQP",
                   bounds=[(0., 1.)] * 3,
                   constraints=[{"type": "eq", "fun": lambda a: a.sum() - 1.}],
                   options={"ftol": 1e-14})
    if not fit.success:
        raise RuntimeError(fit.message)
    a = np.maximum(fit.x, 0.)
    a /= a.sum()
    ibo_grid = ibo_db + np.arange(0, 40.5, 1.0)
    k2_grid = np.array([pa_distortion(i, rapp_p, k_ampm_deg, n=50000, seed=seed)[0] for i in ibo_grid])
    k2_grid[0] = pa_distortion(ibo_db, rapp_p, k_ampm_deg)[0]          # nominal point = budget value
    out = dict(a=a, ibo=ibo_grid, k2=k2_grid, ibo0=ibo_db,
               fit_rms=float(np.sqrt(np.mean((X @ a - g) ** 2))))
    _PA_SPATIAL[key] = out
    return out


def pa_distortion_cov(Cx, pam):
    """Covariance of the PA distortion vector for PA-input covariance Cx [N, N]
    (unit total power: an element at power 1/N runs at the nominal IBO)."""
    N = Cx.shape[0]
    p = np.maximum(np.real(np.diag(Cx)), 1e-30)
    ibo_n = pam["ibo0"] + 10 * np.log10(1.0 / (N * p))
    k2 = 10 ** np.interp(ibo_n, pam["ibo"], np.log10(pam["k2"]))
    sp = 1.0 / p
    R = np.abs(Cx) ** 2
    R *= sp[:, None]; R *= sp[None, :]
    np.minimum(R, 1.0, out=R)
    a1, a2, a3 = pam["a"]
    shape = R * (a1 + R * (a2 + a3 * R))
    sk = np.sqrt(k2)
    shape *= sk[:, None]; shape *= sk[None, :]
    return Cx * shape


def iq_distortion(irr_db=IRR_DB):
    return 10 ** (-irr_db / 10)


def iq_irr_db(gain_db, phase_deg):
    """Image-rejection ratio of an uncalibrated IQ modulator."""
    g, p = 10 ** (gain_db / 20), np.deg2rad(phase_deg)
    return 10 * np.log10((1 + g * g + 2 * g * np.cos(p)) / (1 + g * g - 2 * g * np.cos(p)))


def pn_distortion(fc_hz, bw_hz, f_pll=F_PLL_HZ, l50k_ref=L50K_REF_DBC, lfloor_ref=LFLOOR_REF_DBC):
    """Residual phase variance [rad^2] of a common LO, integrated f_pll .. B/2."""
    mult = 20 * np.log10(fc_hz / REF_HZ)
    L1 = 10 ** ((l50k_ref + mult) / 10)
    Lf = 10 ** ((lfloor_ref + mult) / 10)
    fcorner = 50e3 * np.sqrt(L1 / Lf)
    fmax = bw_hz / 2
    lo, hi = f_pll, min(fcorner, fmax)
    s = 0.0
    if hi > lo:
        s += L1 * 50e3 ** 2 * (1 / lo - 1 / hi)
    lo2 = max(fcorner, f_pll)
    if fmax > lo2:
        s += Lf * (fmax - lo2)
    return float(2 * s)


def pn_l50k_dbc(fc_hz):
    return L50K_REF_DBC + 20 * np.log10(fc_hz / REF_HZ)


def quant_distortion(bits, papr_db=PAPR_DB):
    return 10 ** (-(6.02 * bits + 4.77 - papr_db) / 10)


def dac_bits(k_other2, budget=QUANT_BUDGET, papr_db=PAPR_DB, b_min=2, b_max=14):
    for b in range(b_min, b_max + 1):
        if quant_distortion(b, papr_db) <= budget * k_other2:
            return b
    return b_max


def impairment_budget(fc_hz, bw_hz, rapp_p, k_ampm_deg, ibo_db=6.0, irr_db=IRR_DB,
                      papr_db=PAPR_DB, lfloor_ref=LFLOOR_REF_DBC, bits=None):
    """All kappa^2 terms and the chosen DAC resolution for one band."""
    k_pa, obo = pa_distortion(ibo_db, rapp_p, k_ampm_deg)
    k_iq = iq_distortion(irr_db)
    k_pn = pn_distortion(fc_hz, bw_hz, lfloor_ref=lfloor_ref)
    b = dac_bits(k_pa + k_iq + k_pn, papr_db=papr_db) if bits is None else bits
    k_q = quant_distortion(b, papr_db)
    return dict(k_pa2=k_pa, obo_db=obo, k_iq2=k_iq, k_pn2=k_pn, bits=b, k_q2=k_q,
                k_el2=k_pa, k_ch2=k_iq + k_q,
                evm_db=10 * np.log10(k_pa + k_iq + k_pn + k_q))
