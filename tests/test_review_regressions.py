import numpy as np
import pytest

from subthz_bf.arrays import HybridArray
from subthz_bf.distortion import pa_distortion_cov
from subthz_bf.evaluate import noise_var
from subthz_bf.hardware import band_impairments
from subthz_bf.precoders import sindr, sindr_batch
from subthz_bf.studies import raw_ensemble


def test_two_beam_covariance_is_positive_semidefinite():
    n = np.arange(32)
    W = np.column_stack((np.ones(32), np.exp(2j * np.pi * n / 32))) / 8
    model = band_impairments(300e9, 10e9)["pam"]
    ce = pa_distortion_cov(W @ W.conj().T, model)
    assert np.linalg.eigvalsh(ce).min() >= -1e-12 * np.trace(ce).real


def test_diagonal_control_keeps_element_variance_at_actual_drive():
    model = band_impairments(300e9, 10e9)["pam"]
    h = np.ones((1, 4), dtype=complex)
    w = np.array([[0.5], [0.3j], [0.25], [0.1j]])
    v = np.diag(pa_distortion_cov(w @ w.conj().T, model)).real.sum()
    ref = abs((h.conj() @ w)[0, 0])**2 / (0.03 + v)
    assert sindr(h, np.eye(4), w, [0], 0.03, pam=model, diagonal_pa=True)[0] == pytest.approx(ref)
    assert sindr_batch(h[None], None, w[None], 0.03, pam=model, diagonal_pa=True)[0, 0] == pytest.approx(ref)


def test_custom_snr_does_not_reuse_nominal_digital_result():
    settings = dict(fc=300e9, bw=10e9, n_rf=4, K_grid=[2], draws=1, N=32, kinds=("digital",))
    high = raw_ensemble(**settings, snr_ref_db=25)["se"]["digital"][0, 0]
    low = raw_ensemble(**settings, snr_ref_db=0)["se"]["digital"][0, 0]
    assert high > low


def test_binary_search_respects_tree_depth():
    array = HybridArray(256, 140e9, n_rf=8)
    assert array.acq_time_s("hierarchical") == pytest.approx(0.008)


def test_link_budget_uses_requested_pa_output():
    high = noise_var(300e9, 10e9, 256, "link", p_out_dbm=5)
    low = noise_var(300e9, 10e9, 256, "link", p_out_dbm=2)
    assert low / high == pytest.approx(10**0.3)


def test_square_nonidentity_rf_network_matches_physical_signal():
    h = np.array([[1., 1.]])
    f = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    b = np.array([[1.], [0.]])
    expected = abs((h.conj() @ f @ b)[0, 0])**2
    assert sindr(h, f, b, [0], 1.)[0] == pytest.approx(expected)
    assert sindr_batch(h[None], f, b[None], 1.)[0, 0] == pytest.approx(expected)
