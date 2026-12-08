"""
arrays.py
===============================================================================
Four transmit architectures behind one interface.

  AnalogArray          C = 1 chain,    N phase shifters
  HybridArray          C = N_RF,       N * N_RF phase shifters (fully connected)
  SubarrayHybridArray  C = N_RF,       N phase shifters (block diagonal)
  DigitalArray         C = N,          no phase shifters

precode(H, noise_var) returns (F, B, served) from precoders.py.

Beam re-acquisition after a blockage is a SEARCH POLICY, not a property fixed
by the hardware. Policies (t_dw = per-beam measurement dwell):
  exhaustive    : N_cb / C beams, C beams measured in parallel   (analog: N t_dw)
  hierarchical  : ceil(log2(N)) successive levels, up to two siblings in parallel           (analog: 16 t_dw at N=256)
  sounding      : one uplink pilot slot t_sound plus processing; requires a
                  per-element receive chain (digital only), reciprocity and
                  the user transmitting pilots.
Tracking loop bandwidth follows the beam-dither update rate: one dither beam
per t_dw on a single chain (4-beam dither -> 1/(4 t_dw) update, loop at 0.1 x
update = 25 Hz), or all dither beams in parallel on C >= 4 chains (100 Hz).
"""

import numpy as np

from .precoders import analog_precoder, hybrid_precoder, digital_precoder

T_DWELL_S = 1e-3
T_SOUND_S = 1e-3
N_DITHER = 4


class BeamformingArchitecture:
    kind = "base"

    def __init__(self, N, fc_hz, n_bits=4):
        self.N, self.fc, self.n_bits = int(N), float(fc_hz), n_bits
        self._served_users = []

    n_rf_chains = property(lambda self: 1)
    n_phase_shifters = property(lambda self: self.N)

    def precode(self, H, noise_var=1e-2):
        raise NotImplementedError

    # ---- search and tracking policies
    def acq_time_s(self, policy="exhaustive", t_dw=T_DWELL_S, t_sound=T_SOUND_S):
        C = self.n_rf_chains
        if policy == "exhaustive":
            return int(np.ceil(self.N / C)) * t_dw
        if policy == "hierarchical":
            levels = int(np.ceil(np.log2(self.N)))
            return levels * int(np.ceil(2 / C)) * t_dw
        if policy == "sounding":
            if self.kind != "digital":
                raise ValueError("sounding-based acquisition needs per-element receive chains")
            return t_sound
        raise ValueError(policy)

    def default_policy(self):
        return "sounding" if self.kind == "digital" else "exhaustive"

    def tracking_loop_hz(self, t_dw=T_DWELL_S):
        update_hz = 1.0 / (t_dw * (N_DITHER if self.n_rf_chains < N_DITHER else 1))
        return 0.1 * update_hz


class AnalogArray(BeamformingArchitecture):
    kind = "analog"

    def precode(self, H, noise_var=1e-2, served=None):
        F, B, served = analog_precoder(H, self.N, self.n_bits, served=served)
        self._served_users = served
        return F, B, served


class HybridArray(BeamformingArchitecture):
    kind = "hybrid"
    subarray = False

    def __init__(self, N, fc_hz, n_rf=4, n_bits=4):
        super().__init__(N, fc_hz, n_bits)
        self.n_rf = int(n_rf)

    n_rf_chains = property(lambda self: self.n_rf)
    n_phase_shifters = property(lambda self: self.N * self.n_rf)

    def precode(self, H, noise_var=1e-2, served=None):
        F, B, served = hybrid_precoder(H, self.N, self.n_rf, self.n_bits,
                                       subarray=self.subarray, served=served)
        self._served_users = served
        return F, B, served


class SubarrayHybridArray(HybridArray):
    kind = "subarray"
    subarray = True
    n_phase_shifters = property(lambda self: self.N)


class DigitalArray(BeamformingArchitecture):
    kind = "digital"

    def __init__(self, N, fc_hz, n_bits=4, reg=0.0):
        super().__init__(N, fc_hz, n_bits)
        self.reg = reg

    n_rf_chains = property(lambda self: self.N)
    n_phase_shifters = property(lambda self: 0)

    def precode(self, H, noise_var=1e-2):
        F, B, served = digital_precoder(H, self.N, reg=self.reg)
        self._served_users = served
        return F, B, served


def make_architectures(N, fc_hz, n_rf=8):
    return dict(analog=AnalogArray(N, fc_hz), subarray=SubarrayHybridArray(N, fc_hz, n_rf=n_rf),
                hybrid=HybridArray(N, fc_hz, n_rf=n_rf), digital=DigitalArray(N, fc_hz))
