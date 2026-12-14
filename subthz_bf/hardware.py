"""
hardware.py
===============================================================================
Transmitter power and relative cost by component.

The object is a downlink TRANSMITTER. Power while transmitting:
  P = N P_PA,dc                      PAs (sized for the operating point)
    + N P_elem                       per-element LO / signal distribution, drivers
    + C (P_chain + P_DAC)            per-chain up-conversion (+ I/Q DAC pair)
    + N_PS P_PS                      active phase shifters (analog/hybrid only)
    + P_DSP                          precoding: e_MAC * C * S * f_s
    + P_shared                       synthesizer, control
with C transmit chains (1, N_RF, or N) and S streams. A fully digital array
keeps all N chains active whenever it transmits with its full aperture.

PA: each element radiates P_out (average). The PA is sized so that P_out sits
at the output back-off OBO set by the input back-off (Rapp); efficiency at
back-off follows the class-AB rule PAE = PAE_peak 10^(-OBO/20) (assumption).
DC power = P_out / PAE (driver input power neglected; PA gain >= 10 dB).

Relative cost (normalized to one PA = 1): chain 2.5, phase shifter 0.05,
fixed 5. These are relative weights, not prices.

DAC power per converter: f_s * max(E_FLOOR, FOM_DAC * 2^b). ETSI GR THz 004
(V1.1.1, cl. 5.3.1.2) reports 40-100 mW for 4-6-bit DACs in the 10-20 GHz range
(an energy floor of 2-10 pJ per sample, 4 pJ taken here) and 170-550 mW for
12-14-bit DACs (about 5 fJ per conversion step). At the 6-7 bits needed here
the floor binds. 300 GHz PA peak PAE 9.3 % from
Nakasha et al. (InP MOS-HEMT, 9.2 dBm). All other values are assumptions and
are swept in the sensitivity study.
"""

import numpy as np

from .distortion import impairment_budget, pa_spatial_model

# --------------------------------------------------------------------------- bands
BANDS = {
    28e9:  dict(name="28 GHz", pae_peak=0.30,  rapp_p=3.0, k_ampm_deg=3.0,
                source="literature-typical 28 GHz silicon PA"),
    140e9: dict(name="140 GHz", pae_peak=0.12, rapp_p=2.3, k_ampm_deg=6.0,
                source="literature-typical 140 GHz InP PA"),
    300e9: dict(name="300 GHz", pae_peak=0.093, rapp_p=1.7, k_ampm_deg=10.0,
                source="Nakasha et al. 2025, InP MOS-HEMT, peak PAE 9.3 %"),
}

# --------------------------------------------------------------------------- constants
P_OUT_DBM = 5.0          # average output per element
IBO_DB = 6.0
FOM_DAC = 5e-15          # J per conversion step (high-resolution DACs)
E_DAC_FLOOR = 4e-12      # J per sample (low-resolution DACs, ETSI GR THz 004)
OVERSAMPLE = 1.0         # DAC rate = OVERSAMPLE * B per I/Q branch
P_CHAIN = 0.20           # W per transmit chain, excluding DAC
P_ELEM = 0.10            # W per element (distribution, driver)
P_PS = 0.02              # W per active phase shifter
E_MAC = 0.3e-12          # J per complex multiply-accumulate
P_SHARED = 1.0           # W
COST = dict(pa=1.0, chain=2.5, ps=0.05, fixed=5.0)


def band(fc_hz):
    return BANDS[min(BANDS, key=lambda f: abs(f - fc_hz))]


def pa_dc_per_element(obo_db, pae_peak, p_out_dbm=P_OUT_DBM):
    p_out = 10 ** ((p_out_dbm - 30) / 10)
    return p_out / (pae_peak * 10 ** (-obo_db / 20))


def power_breakdown(arch, bw_hz, n_streams, imp, consts=None, drive=1.0):
    """Component powers [W] for one architecture while transmitting.

    drive: mean of sqrt(N p_n) over elements (evaluate.drive_factor). A class-AB
    PA's DC power scales with the square root of its output power, so an element
    driven below its nominal output draws proportionally less."""
    c = dict(FOM_DAC=FOM_DAC, E_DAC_FLOOR=E_DAC_FLOOR, P_CHAIN=P_CHAIN, P_ELEM=P_ELEM, P_PS=P_PS, E_MAC=E_MAC,
             P_SHARED=P_SHARED, P_OUT_DBM=P_OUT_DBM, PAE_SCALE=1.0)
    c.update(consts or {})
    b = band(arch.fc)
    N, C = arch.N, arch.n_rf_chains
    fs = OVERSAMPLE * bw_hz
    pa = N * pa_dc_per_element(imp["obo_db"], b["pae_peak"] * c["PAE_SCALE"], c["P_OUT_DBM"]) * drive
    out = dict(pa=pa,
               elem=N * c["P_ELEM"],
               chain=C * c["P_CHAIN"],
               dac=C * 2 * max(c["E_DAC_FLOOR"], c["FOM_DAC"] * 2 ** imp["bits"]) * fs,
               ps=arch.n_phase_shifters * c["P_PS"],
               dsp=c["E_MAC"] * C * max(n_streams, 1) * fs,
               shared=c["P_SHARED"])
    out["total"] = sum(out.values())
    return out


def relative_cost(arch, cost=None):
    w = dict(COST)
    w.update(cost or {})
    return (w["pa"] * arch.N + w["chain"] * arch.n_rf_chains
            + w["ps"] * arch.n_phase_shifters + w["fixed"])


def band_impairments(fc_hz, bw_hz, **kw):
    b = band(fc_hz)
    imp = impairment_budget(fc_hz, bw_hz, b["rapp_p"], b["k_ampm_deg"], ibo_db=IBO_DB, **kw)
    imp["pam"] = pa_spatial_model(IBO_DB, b["rapp_p"], b["k_ampm_deg"])
    return imp
