"""
physics.py
===============================================================================
Shared physical layer used by every module: free-space path loss, ITU-R P.676
gaseous attenuation, the uniform-linear-array factor, and the point-to-point
link budget. All architectures therefore see identical propagation physics.

Contents
--------
    C0, KB, T0                       physical constants
    fspl_scalar / fspl_db            Friis free-space path loss
    gaseous_attenuation_db_per_km    ITU-R P.676 reduced line-by-line
    LinkBudget                       P2P link budget (FSPL + P.676 + antennas)

Every model here is first-order / analytic and is flagged as such: none is
measurement-validated against a sub-THz campaign. This disclosure is inherited
by every result that uses this module.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
C0 = 299_792_458.0          # speed of light [m/s]
KB = 1.380_649e-23          # Boltzmann constant [J/K]
T0 = 290.0                  # reference noise temperature [K]


def fspl_scalar(f_hz, d_m):
    """Scalar free-space path loss [dB].  FSPL = 20 log10(4*pi*d*f / c)."""
    return 20.0 * np.log10(4.0 * np.pi * d_m * f_hz / C0)


def fspl_db(f_hz, d_m):
    """Vectorized FSPL [dB] with (d, f) broadcasting."""
    f_hz = np.asarray(f_hz, dtype=float)
    d_m = np.asarray(d_m, dtype=float)
    return 20.0 * np.log10(4.0 * np.pi * np.outer(d_m, f_hz) / C0).squeeze()


# ---------------------------------------------------------------------------
# ITU-R P.676 reduced line-by-line gaseous attenuation
# ---------------------------------------------------------------------------
_O2_LINES = np.array([
    [50.474214, 0.975, 9.651], [50.987745, 2.529, 8.653], [51.503360, 6.193, 7.709],
    [52.021429, 14.320, 6.819], [52.542418, 31.240, 5.983], [53.066934, 64.290, 5.201],
    [53.595775, 124.600, 4.474], [54.130025, 227.300, 3.800], [54.671180, 389.700, 3.182],
    [55.221384, 627.100, 2.618], [55.783815, 945.300, 2.109], [56.264774, 543.400, 0.014],
    [56.363399, 1331.800, 1.654], [56.968211, 1746.600, 1.255], [57.612486, 2120.100, 0.910],
    [58.323877, 2363.700, 0.621], [58.446588, 1442.100, 0.083], [59.164204, 2379.900, 0.387],
    [59.590983, 2090.700, 0.207], [60.306056, 2103.400, 0.207], [60.434778, 2438.000, 0.386],
    [61.150562, 2479.500, 0.621], [61.800158, 2275.900, 0.910], [62.411220, 1915.400, 1.255],
    [62.486253, 1503.000, 0.083], [62.997984, 1490.200, 1.654], [63.568526, 1078.000, 2.108],
    [64.127775, 728.700, 2.617], [64.678910, 461.300, 3.181], [65.224078, 274.000, 3.800],
    [65.764779, 153.000, 4.473], [66.302096, 80.400, 5.200], [66.836834, 39.800, 5.982],
    [67.369601, 18.560, 6.818], [67.900868, 8.172, 7.708], [68.431006, 3.397, 8.652],
    [68.960312, 1.334, 9.650], [118.750334, 940.300, 0.010], [368.498246, 67.400, 0.048],
    [424.763020, 637.700, 0.044], [487.249273, 237.400, 0.049],
])
_H2O_LINES = np.array([
    [22.235080, 0.1130, 2.143, 2.811], [67.803960, 0.0012, 8.735, 2.858],
    [119.995940, 0.0008, 8.356, 2.948], [183.310087, 2.4200, 0.668, 3.050],
    [321.225630, 0.0483, 6.181, 2.303], [325.152888, 1.4990, 1.540, 2.783],
    [380.197353, 11.5200, 1.048, 2.693], [390.134508, 0.0011, 9.694, 2.227],
    [439.150807, 0.3340, 3.595, 3.180], [443.018343, 0.5100, 5.048, 3.290],
    [448.001085, 4.7450, 1.405, 2.230],
])


def _water_vapor_density(T_C, RH_percent, P_hPa=1013.25):
    e_s = 6.1121 * np.exp((17.502 * T_C) / (T_C + 240.97))
    e = RH_percent / 100.0 * e_s
    return 216.7 * e / (T_C + 273.15), e


def gaseous_attenuation_db_per_km(f_ghz, T_C=20.0, RH_percent=60.0, P_hPa=1013.25):
    """ITU-R P.676-13 Annex 1 line-by-line specific attenuation [dB/km] (see itu.py)."""
    from .itu import gamma_gas_db_per_km
    return gamma_gas_db_per_km(f_ghz, T_C, RH_percent, P_hPa)


class ULA:
    """Uniform linear array (array factor shared by all modules).

    Half-wavelength spacing at the design (carrier) frequency; analog phase
    weights fixed at carrier for a target steering angle. Used by the
    impairment engine (impairments.py). The arrays module wraps this
    same array factor inside its architecture classes, so geometry is identical
    everywhere.
    """

    def __init__(self, N, fc_hz, d_spacing=None, steer_deg=0.0):
        self.N = N; self.fc = fc_hz
        lam_c = C0 / fc_hz
        self.d = (lam_c / 2.0) if d_spacing is None else d_spacing
        self.steer = np.deg2rad(steer_deg)
        n = np.arange(N)
        self.phase_weights = np.exp(-1j * 2 * np.pi * self.d / lam_c
                                    * n * np.sin(self.steer))

    def array_factor(self, theta_rad, f_hz):
        lam = C0 / f_hz
        n = np.arange(self.N)
        steering = np.exp(1j * 2 * np.pi * self.d / lam
                          * np.outer(np.sin(np.atleast_1d(theta_rad)), n))
        return steering @ self.phase_weights

    def gain_loss_db(self, theta_err_rad, f_hz):
        """Pointing-error gain loss [dB] (<=0) vs boresight, chunked/vectorized."""
        th = np.atleast_1d(np.asarray(theta_err_rad, dtype=float))
        out = np.empty(th.shape, dtype=float)
        CH = 50_000
        for i in range(0, th.size, CH):
            af = self.array_factor(th[i:i + CH], f_hz)
            out[i:i + CH] = 20.0 * np.log10(np.abs(af) / self.N + 1e-12)
        return out if np.ndim(theta_err_rad) else float(out[0])


class LinkBudget:
    """Point-to-point link budget (FSPL + P.676 + antenna gains + noise)."""

    def __init__(self, Pt_dbm=10.0, Gt_dbi=45.0, Gr_dbi=15.0,
                 B_hz=2.16e9, NF_db=10.0, T_C=20.0):
        self.Pt = Pt_dbm; self.Gt = Gt_dbi; self.Gr = Gr_dbi
        self.B = B_hz; self.NF = NF_db; self.T_C = T_C

    def rx_power_dbm(self, f_hz, d_m, RH_percent=60.0):
        L_fspl = fspl_scalar(f_hz, d_m)
        gamma = gaseous_attenuation_db_per_km(f_hz / 1e9, self.T_C, RH_percent)
        return self.Pt + self.Gt + self.Gr - L_fspl - gamma * (d_m / 1000.0)

    def noise_power_dbm(self, B_hz=None):
        B = self.B if B_hz is None else B_hz
        return 10.0 * np.log10(KB * T0 * B / 1e-3) + self.NF

    def snr_db(self, f_hz, d_m, RH_percent=60.0, B_hz=None):
        return self.rx_power_dbm(f_hz, d_m, RH_percent) - self.noise_power_dbm(B_hz)
