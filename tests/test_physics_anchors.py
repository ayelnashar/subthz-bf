"""
Anchor and invariant tests for subthz_bf v1.0.

Each test pins a model to an analytic value, a standard's published number, or
an invariant the paper relies on.  Run: pytest -q
"""
import numpy as np
import pytest

from subthz_bf import physics, itu, distortion, hardware, availability
from subthz_bf.channel import user_population, make_paths
from subthz_bf.evaluate import (pop_arrays, channel_tensor, evaluate, kstar_summary,
                                first_crossing, noise_var)
from subthz_bf.arrays import make_architectures, DigitalArray, HybridArray
from subthz_bf.precoders import (per_antenna_scale, sindr, sindr_batch, quantize_phase_cm,
                                 digital_precoder)
from subthz_bf.studies import squint_scalar_db, raw_ensemble, kstar_from_raw

FC, BW, N = 300e9, 10e9, 256


@pytest.fixture(scope="module")
def pop():
    return pop_arrays(user_population(16, seed=11))


# ------------------------------------------------------------------ propagation and ITU-R
def test_fspl_300ghz_100m():
    assert abs(physics.fspl_scalar(300e9, 100) - 121.99) < 0.05


def test_p838_coefficients_match_itur():
    k, a = itu.p838_coefficients(140)[:2]
    assert abs(k - 1.55829) < 1e-4


def test_rain_inverse_roundtrip():
    A = itu.rain_db_per_km(140, 25.0) * 0.3
    assert abs(itu.rain_rate_for_attenuation(140, A, 0.3) - 25.0) < 1e-6


@pytest.mark.parametrize("f,lo,hi", [(28, 0.05, 0.3), (60, 10, 20), (140, 0.3, 1.5), (300, 2, 8)])
def test_p676_gas_bands(f, lo, hi):
    g = itu.gamma_gas_db_per_km(f)
    assert lo < g < hi


def test_physics_gas_delegates_to_itu():
    assert physics.gaseous_attenuation_db_per_km(140) == pytest.approx(itu.gamma_gas_db_per_km(140))


def test_p837_exceedance_monotone():
    r = [itu.rain_exceedance("Dubai", R) for R in (5, 20, 60)]
    assert r[0] > r[1] > r[2] > 0


# ------------------------------------------------------------------ channel and precoders
def test_wideband_channel_frequency_selective():
    pa = pop_arrays(user_population(4, seed=2))
    H = channel_tensor(pa, 4, 64, [FC - 4e9, FC + 4e9], FC)
    assert np.linalg.norm(H[0] - H[1]) > 0.1 * np.linalg.norm(H[0])


def test_rf_networks_constant_modulus(pop):
    H = channel_tensor(pop, 8, N, [FC], FC)[0]
    for a in make_architectures(N, FC, n_rf=8).values():
        F, B, s = a.precode(H)
        m = np.abs(F[np.abs(F) > 0])
        assert np.allclose(m, m[0])


def test_phase_quantizer_levels():
    v = quantize_phase_cm(np.exp(1j * np.linspace(0, 6, 50)), 4)
    ph = np.mod(np.angle(v), 2 * np.pi / 16)
    assert np.allclose(np.minimum(ph, 2 * np.pi / 16 - ph), 0, atol=1e-9)


def test_digital_zf_nulls_interference(pop):
    H = channel_tensor(pop, 8, N, [FC], FC)[0]
    F, B, s = digital_precoder(H, N)
    G = H.conj() @ F @ B
    off = G - np.diag(np.diag(G))
    assert np.max(np.abs(off)) < 1e-8 * np.max(np.abs(np.diag(G)))


def test_per_antenna_limit(pop):
    H = channel_tensor(pop, 8, N, [FC], FC)[0]
    F, B, s = digital_precoder(H, N)
    Bs, c = per_antenna_scale(F, B)
    assert np.max(np.sum(np.abs(F @ Bs) ** 2, axis=1)) <= 1 / N * (1 + 1e-12)


def test_distortion_lowers_rate(pop):
    a = DigitalArray(N, FC)
    clean = evaluate(a, pop, 8, BW, distortion=False)["se"]
    dirty = evaluate(a, pop, 8, BW)["se"]
    assert dirty < clean


def test_sindr_batch_matches_single(pop):
    H = channel_tensor(pop, 6, N, [FC], FC)[0]
    F, B, s = HybridArray(N, FC, n_rf=4).precode(H)
    one = sindr(H, F, B, s, 0.01, 0.01, 0.02, 0.003)
    two = sindr_batch(H[s][None], F, B[None], 0.01, 0.01, 0.02, 0.003)[0]
    assert np.allclose(one, two)


def test_wideband_n_sub1_equals_carrier(pop):
    a = HybridArray(N, FC, n_rf=4)
    assert evaluate(a, pop, 8, BW, n_sub=1)["se"] == pytest.approx(evaluate(a, pop, 8, BW)["se"])


# ------------------------------------------------------------------ impairments and hardware
def test_pn_scales_20log_fc():
    assert distortion.pn_l50k_dbc(300e9) - distortion.pn_l50k_dbc(30e9) == pytest.approx(20.0, abs=1e-9)


def test_uncalibrated_irr():
    assert distortion.iq_irr_db(1.0, 4.0) == pytest.approx(23.4, abs=0.2)


def test_dac_rule_quantization_small():
    imp = hardware.band_impairments(300e9, 10e9)
    other = imp["k_pa2"] + imp["k_iq2"] + imp["k_pn2"]
    assert imp["k_q2"] <= 0.122 * other + 1e-15


def test_digital_draws_more_power_than_hybrid():
    imp = hardware.band_impairments(FC, BW)
    A = make_architectures(N, FC, n_rf=8)
    pd = hardware.power_breakdown(A["digital"], BW, 8, imp)["total"]
    ph = hardware.power_breakdown(A["hybrid"], BW, 8, imp)["total"]
    assert pd > ph > 0


def test_relative_cost_order():
    A = make_architectures(N, FC, n_rf=8)
    c = {k: hardware.relative_cost(a) for k, a in A.items()}
    assert c["analog"] < c["subarray"] < c["hybrid"] < c["digital"]


# ------------------------------------------------------------------ metric and statistics
def test_first_crossing():
    assert first_crossing([-1, -0.5, 0.2, -0.1], np.array([2, 3, 4, 5])) == 4
    assert first_crossing([-1, -1], np.array([2, 3])) == np.inf


def test_kstar_summary_ci_contains_point():
    rng = np.random.default_rng(0)
    g = np.arange(1, 41)
    h = np.ones((30, 40)); d = 0.5 + g / 30 + 0.05 * rng.normal(size=(30, 40))
    s = kstar_summary(h, d, g, n_boot=300)
    assert s["ci"][0] <= s["kstar"] <= s["ci"][1]


def test_link_noise_grows_with_bandwidth():
    assert noise_var(140e9, 10e9, N, "link") == pytest.approx(10 * noise_var(140e9, 1e9, N, "link"))


def test_small_ensemble_crossover_finite():
    raw = raw_ensemble(FC, BW, 4, np.arange(2, 65), draws=3)
    s = kstar_from_raw(raw, n_boot=50)
    assert np.isfinite(s["kstar"]) and 4 < s["kstar"] < 64


# ------------------------------------------------------------------ wideband scalar and availability
def test_squint_eq5():
    assert squint_scalar_db() == pytest.approx(-13.45, abs=0.05)


def test_search_outage_exact():
    lam, tau, t = 0.1, 1.0, 0.256
    assert availability.search_outage(t, lam, tau) == pytest.approx(lam / (1 + lam * tau) * tau * (1 - np.exp(-t / tau)))


def test_recovered_fraction_limits():
    assert availability.recovered_fraction(0.0) == 1.0
    assert availability.recovered_fraction(10.0) < 1e-4


def test_availability_falls_with_range():
    a = make_architectures(N, 140e9, n_rf=8)["hybrid"]
    av = [availability.annual_availability(a, d, "Dubai", pointing_loss_db=0.1)["availability"] for d in (100, 400, 1200)]
    assert av[0] >= av[1] >= av[2]


def test_digital_sounding_beats_analog_exhaustive():
    A = make_architectures(N, 140e9, n_rf=8)
    ua = availability.annual_availability(A["analog"], 200, "Dubai", pointing_loss_db=0.1)["availability"]
    ud = availability.annual_availability(A["digital"], 200, "Dubai", pointing_loss_db=0.1)["availability"]
    assert ud > ua


# ------------------------------------------------------------------ v1.1: spatial distortion, scheduling, dynamics
from subthz_bf.distortion import pa_spatial_model, pa_distortion_cov
from subthz_bf.evaluate import drive_factor, schedule, blocked_rate, precode_served
from subthz_bf.precoders import per_antenna_scale as _pas


def test_pa_covariance_rank_one_is_coherent():
    pam = pa_spatial_model(6.0, 1.7, 10.0)
    w = np.exp(1j * np.linspace(0, 3, 64))[:, None] / 8.0          # equal power, total 1
    Ce = pa_distortion_cov(w @ w.conj().T, pam)
    k2 = pam["k2"][0]
    assert np.allclose(Ce, k2 * (w @ w.conj().T), rtol=1e-9, atol=1e-15)


def test_pa_covariance_diagonal_matches_scalar_budget():
    pam = pa_spatial_model(6.0, 1.7, 10.0)
    rng = np.random.default_rng(1)
    W = (rng.normal(size=(32, 8)) + 1j * rng.normal(size=(32, 8)))
    W /= np.sqrt(np.max(np.sum(np.abs(W) ** 2, axis=1)) * 32)        # strongest element at 1/N
    Ce = pa_distortion_cov(W @ W.conj().T, pam)
    p = np.sum(np.abs(W) ** 2, axis=1); n = int(np.argmax(p))
    assert Ce[n, n].real == pytest.approx(pam["k2"][0] * p[n], rel=1e-9)


def test_spherical_channel_far_field_limit():
    pa = pop_arrays(user_population(4, seed=3))
    Hp = channel_tensor(pa, 4, 64, [FC], FC)[0]
    Hs = channel_tensor(pa, 4, 64, [FC], FC, range_m=1e6)[0]
    assert np.max(np.abs(Hp - Hs)) < 1e-3


def test_p837_monthly_ccdf_matches_itur():
    # itur 0.4.0 unavailability_from_rainfall_rate [%]
    assert itu.rain_exceedance("Dubai", 100) * 100 == pytest.approx(2.9795e-4, rel=1e-3)
    assert itu.rain_exceedance("Kuala Lumpur", 0.01) * 100 == pytest.approx(4.55713, rel=1e-5)
    assert itu.rain_exceedance("Frankfurt", 20) * 100 == pytest.approx(0.021581, rel=1e-3)


def test_drive_factor_bounds(pop):
    H = channel_tensor(pop, 8, N, [FC], FC)[0]
    A = make_architectures(N, FC, n_rf=8)
    F, B, s = A["analog"].precode(H); B, _ = _pas(F, B)
    assert drive_factor(F @ B) == pytest.approx(1.0)
    F, B, s = precode_served(A["digital"], H, list(range(8))); B, _ = _pas(F, B)
    assert 0 < drive_factor(F @ B) <= 1.0 + 1e-12


def test_omega_schedule_not_worse_than_all_users(pop):
    a = DigitalArray(N, FC)
    for K in (8, 16):
        assert evaluate(a, pop, K, BW)["omega"] >= evaluate(a, pop, K, BW, sched="all")["omega"] - 1e-9


def test_blocked_rate_single_user_duty():
    a = make_architectures(N, 140e9, n_rf=8)["analog"]
    pa = pop_arrays(user_population(8, seed=4000))
    r, duty, clear = blocked_rate(a, pa, 8, 5e9, 0.1, 1.0, "exhaustive")
    assert duty == pytest.approx(1 - availability.search_outage(a.acq_time_s("exhaustive")))
    assert r <= clear * duty * (1 + 1e-12)


def test_jitter_rms_and_breakpoint():
    a = make_architectures(N, 140e9, n_rf=8)["hybrid"]
    assert availability.tracked_pointing_loss_db(a, 200)[0] < 0.01
    assert availability.reroute_breakpoint_m(a, "Dubai") == pytest.approx(951.9, abs=3.0)
