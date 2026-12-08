"""
precoders.py
===============================================================================
Transmit precoders and the distortion-aware rate for the four architectures.

Every precoder returns (F, B, served): F is the N x C map from C transmit chains
to N antennas, B the C x S baseband matrix, W = F B. Conventions:
  * received sample at user u: y_u = h_u^H W s + noise (numpy: vdot(h_u, w)).
  * total transmit power is 1 before the per-antenna limit (W columns have
    power 1/S each, equal power per stream).

Architectures
  analog    : C = 1. One quantized DFT beam; the (user, beam) pair with the
              largest gain is served.
  fc hybrid : C = N_RF. Every RF column is CONSTANT MODULUS (phase shifters
              only): entries exp(j q(angle(h_u))) / sqrt(N), q = n-bit phase
              quantizer. Users chosen by semi-orthogonal user selection [37];
              baseband strict ZF on the effective channel H_sel^H F (minimum-
              norm pseudo-inverse when C > S, so every chain is used).
  subarray  : C = N_RF disjoint blocks of M = N/N_RF elements, constant modulus
              within each block; same scheduler and same baseband ZF as fc.
  digital   : C = N (one chain per element), F = I, strict ZF over all K users.

The SAME scheduler, baseband rule (strict ZF) and power rule (equal power per
stream) are used for the hybrids in narrowband and wideband evaluations.

Distortion-aware SINR (transmit impairments), for user u:
  D_u = k_el^2 sum_n |h_un|^2 p_n          per-element terms (PA)
      + k_ch^2 sum_j P_j |h_u^H f_j|^2     per-chain terms (IQ, DAC quantization)
      + k_pn^2 sum_s |h_u^H w_s|^2         common-LO residual phase noise
with p_n the power at antenna n and P_j the power of chain j. For the digital
array F = I, so per-chain distortion is spatially uncorrelated (no array gain),
whereas in the hybrids it is beamformed through the RF column like the signal.
"""

import numpy as np

from .distortion import pa_distortion_cov


# --------------------------------------------------------------------------- RF primitives
def quantize_phase_cm(v, n_bits=4):
    """Constant-modulus vector: quantized phases of v, entries 1/sqrt(len(v))."""
    ph = np.angle(v)
    if n_bits and n_bits > 0:
        step = 2 * np.pi / 2 ** n_bits
        ph = step * np.round(ph / step)
    return np.exp(1j * ph) / np.sqrt(len(v))


def dft_codebook(N, n_bits=4):
    """N quantized DFT beams covering sin(theta) in [-1, 1), unit norm columns."""
    n = np.arange(N)
    u = -1 + 2 * np.arange(N) / N
    return np.stack([quantize_phase_cm(np.exp(1j * np.pi * ui * n), n_bits) for ui in u], axis=1)


def sus_select(H, n_max):
    """Semi-orthogonal user selection (greedy, Yoo-Goldsmith style)."""
    K = H.shape[0]
    n_max = min(n_max, K)
    sel, basis = [], []
    resid = H.copy()
    for _ in range(n_max):
        norms = np.linalg.norm(resid, axis=1)
        norms[sel] = -1
        u = int(np.argmax(norms))
        sel.append(u)
        q = resid[u] / (np.linalg.norm(resid[u]) + 1e-15)
        basis.append(q)
        resid = resid - np.outer(resid @ q.conj(), q)
    return sel


# --------------------------------------------------------------------------- precoders
def _equal_power(F, B):
    """Scale stream columns of B so each stream carries power 1/S at the antennas."""
    W = F @ B
    S = W.shape[1]
    norms = np.linalg.norm(W, axis=0)
    norms[norms < 1e-15] = 1.0
    return B / norms[None, :] / np.sqrt(S)


def analog_precoder(H, N, n_bits=4, codebook=None, served=None):
    """Best (user, beam) pair of the codebook, or the best beam for a given user."""
    CB = dft_codebook(N, n_bits) if codebook is None else codebook
    gains = np.abs(H.conj() @ CB) ** 2
    if served is not None:
        u = int(served[0]); b = int(np.argmax(gains[u]))
    else:
        u, b = np.unravel_index(np.argmax(gains), gains.shape)
    F = CB[:, [b]]
    B = np.ones((1, 1), dtype=complex)
    return F, B, [int(u)]


def _hybrid_rf(H, served, N, n_rf, n_bits, subarray):
    F = np.zeros((N, n_rf), dtype=complex)
    M = N // n_rf
    for j in range(n_rf):
        u = served[j % len(served)]
        if subarray:
            blk = slice(j * M, (j + 1) * M)
            F[blk, j] = quantize_phase_cm(H[u, blk], n_bits)
        else:
            F[:, j] = quantize_phase_cm(H[u], n_bits)
    return F


def hybrid_baseband(Hsel, F):
    """Strict ZF on the effective channel (minimum-norm when C > S)."""
    G = Hsel.conj() @ F
    return np.linalg.pinv(G)


def hybrid_precoder(H, N, n_rf, n_bits=4, subarray=False, served=None):
    if subarray and N % n_rf:
        raise ValueError("N must be divisible by n_rf for the subarray hybrid")
    served = sus_select(H, n_rf) if served is None else served
    F = _hybrid_rf(H, served, N, n_rf, n_bits, subarray)
    B = _equal_power(F, hybrid_baseband(H[served], F))
    return F, B, served


def digital_precoder(H, N, reg=0.0):
    """Strict ZF (reg = 0) or regularized ZF over all K users; equal power."""
    K = H.shape[0]
    G = H.conj()
    Gh = G.conj().T
    gram = G @ Gh
    if reg > 0:
        B = Gh @ np.linalg.inv(gram + reg * np.eye(K))
    elif np.linalg.cond(gram) < 1e10:
        B = Gh @ np.linalg.inv(gram)          # = pinv(G) for full row rank
    else:
        B = np.linalg.pinv(G)
    F = np.eye(N, dtype=complex)
    return F, _equal_power(F, B), list(range(K))


# --------------------------------------------------------------------------- per-antenna limit
def per_antenna_scale(F, B):
    """Scale so the strongest antenna radiates at most 1/N of the nominal total.

    Models PAs sized for equal per-element average output: the precoder may not
    ask any element for more than its share. Returns scaled B and the factor.
    """
    W = F @ B
    N = W.shape[0]
    pmax = np.max(np.sum(np.abs(W) ** 2, axis=1))
    c = min(1.0, (1.0 / N) / max(pmax, 1e-30))
    return B * np.sqrt(c), c


# --------------------------------------------------------------------------- rate
def sindr(H, F, B, served, noise_var, k_el2=0.0, k_ch2=0.0, k_pn2=0.0, pam=None, diagonal_pa=False):
    """Per-stream signal-to-interference-noise-and-distortion ratio.

    PA distortion: with pam (distortion.pa_spatial_model) the full spatial
    covariance C_e(W W^H) is used. diagonal_pa keeps its diagonal only.
    Without a PA model, the scalar-power fallback is
    k_el2 * sum_n |h_n|^2 p_n (kept only for comparison)."""
    eye = F.shape[0] == F.shape[1] and np.array_equal(F, np.eye(F.shape[0], dtype=F.dtype))
    W = B if eye else F @ B
    Hs = H[served]
    G = Hs.conj() @ W                                    # S x S
    rx = np.abs(G) ** 2
    sig = np.diag(rx)
    interf = rx.sum(axis=1) - sig
    P_ch = np.sum(np.abs(B) ** 2, axis=1)               # C (F columns are unit norm)
    if pam is not None:
        Ce = pa_distortion_cov(W @ W.conj().T, pam)
        if diagonal_pa:
            d_el = np.abs(Hs)**2 @ np.diag(Ce).real
        else:
            d_el = np.real(np.sum((Hs.conj() @ Ce) * Hs, axis=1))
    else:
        p_ant = np.sum(np.abs(W) ** 2, axis=1)
        d_el = k_el2 * (np.abs(Hs) ** 2 @ p_ant)
    d_ch = k_ch2 * ((np.abs(Hs) ** 2 if eye else np.abs(Hs.conj() @ F) ** 2) @ P_ch)
    d_pn = k_pn2 * rx.sum(axis=1)
    return sig / (interf + noise_var + d_el + d_ch + d_pn)


def sindr_batch(Hs, F, B, noise_var, k_el2=0.0, k_ch2=0.0, k_pn2=0.0, pam=None, diagonal_pa=False):
    """sindr() for a stack of subbands. Hs [n, S, N] (served rows), F [N, C] or
    None for the digital array (F = I), B [n, C, S]. Returns [n, S].

    PA distortion with pam: the memoryless PA acts on the time-domain signal,
    whose covariance is the band average of W_l W_l^H; its distortion
    covariance C_e is taken as spectrally flat across the band."""
    W = B if F is None else F @ B
    G = Hs.conj() @ W
    rx = np.abs(G) ** 2
    sig = np.diagonal(rx, axis1=1, axis2=2)
    interf = rx.sum(axis=2) - sig
    P_ch = np.sum(np.abs(B) ** 2, axis=2)
    a2 = np.abs(Hs) ** 2
    if pam is not None:
        W32 = W.astype(np.complex64)
        Cbar = np.einsum("nis,njs->ij", W32, W32.conj(), optimize=True).astype(np.complex128) / W.shape[0]
        Ce = pa_distortion_cov(Cbar, pam).astype(np.complex64)
        H32 = Hs.astype(np.complex64)
        if diagonal_pa:
            d_el = a2 @ np.diag(Ce).real
        else:
            d_el = np.real(np.sum((H32.conj() @ Ce) * H32, axis=2)).astype(float)
    else:
        p_ant = np.sum(np.abs(W) ** 2, axis=2)
        d_el = k_el2 * np.einsum("nsk,nk->ns", a2, p_ant)
    HF2 = a2 if F is None else np.abs(Hs.conj() @ F) ** 2
    d_ch = k_ch2 * np.einsum("nsc,nc->ns", HF2, P_ch)
    d_pn = k_pn2 * rx.sum(axis=2)
    return sig / (interf + noise_var + d_el + d_ch + d_pn)


def equal_power_batch(F, B):
    W = B if F is None else F @ B
    nrm = np.linalg.norm(W, axis=1)
    nrm[nrm < 1e-15] = 1.0
    return B / nrm[:, None, :] / np.sqrt(W.shape[2])


def per_antenna_scale_batch(F, B):
    W = B if F is None else F @ B
    N = W.shape[1]
    pmax = np.max(np.sum(np.abs(W) ** 2, axis=2), axis=1)
    c = np.minimum(1.0, (1.0 / N) / np.maximum(pmax, 1e-30))
    return B * np.sqrt(c)[:, None, None]


def sum_se(H, F, B, served, noise_var, **kappa):
    return float(np.sum(np.log2(1.0 + sindr(H, F, B, served, noise_var, **kappa))))
