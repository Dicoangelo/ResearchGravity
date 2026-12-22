"""Part II: SYK-RIP - Fast-Scrambling Sparse SYK Tensor Compressed Sensing.

Builds exact Jordan-Wigner q=4 Majorana SYK Hamiltonians (n = 12, 14, 16; Hilbert dim
N = 64, 128, 256, plus an n = 18 single even-parity sector N_eff = 256 confirmation),
verifies exact Clifford anticommutation / Hermiticity / fermion-parity superselection,
evolves U_SYK(t) = exp(-i H_SYK t) across sparsity p_keep in {0.05, 0.15, 0.50, 1.00}
and scrambling times t in {0.1, 0.5, 1.5, 3.0, 6.0}, and measures:
  - OTOC scrambling decay F(t) = (1/N) Re Tr(W(t) V W(t) V)
  - Many-body spectral chaos <r> inside parity sector
  - Diagonal RIP delta_1, normalized mutual coherence mu(A), Welch ratio mu/mu_Welch
  - Empirical Monte Carlo RIP constant delta_s
  - Exact s-sparse recovery phase transition (100 complex signals/cell via OMP, plus
    complex ADMM Basis Pursuit cross-check on headline comparisons)

Head-to-head controls at t = 3.0 (identical N, m, and balanced parity mask Omega):
  1. Dense Haar/Complex Gaussian sensing (m*N complex = 2*m*N real params)
  2. Subsampled Unitary DFT/FFT
  3. Integrable Diagonal Ising Z-model (non-scrambling control)
  4. Integrable Free-Fermion q=2 SYK (non-diagonal integrable control)
  5. Sparse SYK-RIP (exponentially fewer parameters than Dense Gaussian)
"""

from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np


# ----------------------------------------------------------------------
# O(1) Bitmask Pauli-String Algebra for Exact Majorana Operators
# ----------------------------------------------------------------------


def _popcount_array(arr: np.ndarray) -> np.ndarray:
    # Fast vectorized popcount for uint32 arrays
    x = arr.astype(np.uint32, copy=True)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    return (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24


def _pauli_mul(
    p1: tuple[int, int, complex], p2: tuple[int, int, complex]
) -> tuple[int, int, complex]:
    f1, z1, a1 = p1
    f2, z2, a2 = p2
    sign = -1.0 if ((f2 & z1).bit_count() & 1) else 1.0
    return (f1 ^ f2, z1 ^ z2, a1 * a2 * sign)


def build_majoranas(n_maj: int) -> list[tuple[int, int, complex]]:
    """Return Jordan-Wigner Majoranas psi_0..psi_{n-1} as (flip_mask, z_mask, alpha).

    Operator action: P(f, z, a) |x> = a * (-1)^{popcount(x & z)} |x ^ f>.
    """
    if n_maj % 2 != 0:
        raise ValueError("n_maj must be even")
    nq = n_maj // 2
    majs: list[tuple[int, int, complex]] = []
    for k in range(nq):
        z_prefix = (1 << k) - 1
        bit_k = 1 << k
        # psi_{2k} = Z^{<k} X_k
        majs.append((bit_k, z_prefix, 1.0 + 0.0j))
        # psi_{2k+1} = Z^{<k} Y_k, where Y|x_k> = i * (-1)^{x_k} |1 - x_k>
        majs.append((bit_k, z_prefix | bit_k, 1.0j))
    return majs


def _pauli_to_dense(p: tuple[int, int, complex], dim: int) -> np.ndarray:
    f, z, a = p
    idx = np.arange(dim, dtype=np.uint32)
    signs = np.where((_popcount_array(idx & np.uint32(z)) & 1) == 1, -1.0, 1.0)
    mat = np.zeros((dim, dim), dtype=np.complex128)
    mat[idx ^ np.uint32(f), idx] = a * signs
    return mat


def _build_hamiltonian_sector_from_terms(
    terms: list[tuple[int, int, complex]],
    coeffs: np.ndarray,
    basis_idx: np.ndarray,
    pos_map: np.ndarray,
) -> np.ndarray:
    """Assemble Hermitian Hamiltonian restricted to a parity basis sector."""
    dim_s = len(basis_idx)
    H = np.zeros((dim_s, dim_s), dtype=np.complex128)
    cols = np.arange(dim_s, dtype=np.int32)
    for (f, z, a), j_val in zip(terms, coeffs):
        if j_val == 0.0:
            continue
        rows = pos_map[basis_idx ^ np.uint32(f)]
        signs = np.where((_popcount_array(basis_idx & np.uint32(z)) & 1) == 1, -1.0, 1.0)
        H[rows, cols] += (j_val * a) * signs
    # Enforce exact machine Hermiticity
    return 0.5 * (H + H.conj().T)


def _verify_majorana_algebra(n_maj: int) -> dict[str, Any]:
    dim = 1 << (n_maj // 2)
    majs = build_majoranas(n_maj)
    max_err = 0.0
    for a in range(n_maj):
        # Check Hermiticity: psi_a^dag = psi_a
        ma_d = _pauli_to_dense(majs[a], dim)
        max_err = max(max_err, float(np.max(np.abs(ma_d.conj().T - ma_d))))
        for b in range(a, n_maj):
            p1 = _pauli_mul(majs[a], majs[b])
            p2 = _pauli_mul(majs[b], majs[a])
            if a == b:
                # psi_a^2 = I => flip=0, z=0, alpha=+1
                err = abs(p1[0]) + abs(p1[1]) + abs(p1[2] - 1.0)
            else:
                # anticommute => same flip, same z, alpha1 + alpha2 = 0
                err = abs(p1[0] ^ p2[0]) + abs(p1[1] ^ p2[1]) + abs(p1[2] + p2[2])
            max_err = max(max_err, float(err))
    return {"n_maj": n_maj, "dim": dim, "max_clifford_err": max_err, "pass": max_err < 1e-12}


def _parity_split(n_maj: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nq = n_maj // 2
    dim = 1 << nq
    idx = np.arange(dim, dtype=np.uint32)
    par = _popcount_array(idx) & 1
    even_idx = idx[par == 0]
    odd_idx = idx[par == 1]
    even_map = np.full(dim, -1, dtype=np.int32)
    odd_map = np.full(dim, -1, dtype=np.int32)
    even_map[even_idx] = np.arange(len(even_idx), dtype=np.int32)
    odd_map[odd_idx] = np.arange(len(odd_idx), dtype=np.int32)
    return even_idx, odd_idx, even_map, odd_map


def _precompute_q4_terms(n_maj: int) -> list[tuple[int, int, complex]]:
    majs = build_majoranas(n_maj)
    terms: list[tuple[int, int, complex]] = []
    for a, b, c, d in itertools.combinations(range(n_maj), 4):
        p = _pauli_mul(_pauli_mul(majs[a], majs[b]), _pauli_mul(majs[c], majs[d]))
        terms.append(p)
    return terms


def _precompute_q2_terms(n_maj: int) -> list[tuple[int, int, complex]]:
    majs = build_majoranas(n_maj)
    terms: list[tuple[int, int, complex]] = []
    for a, b in itertools.combinations(range(n_maj), 2):
        f, z, alpha = _pauli_mul(majs[a], majs[b])
        # q=2 needs factor i for Hermiticity: (i psi_a psi_b)^dag = i psi_a psi_b
        terms.append((f, z, 1.0j * alpha))
    return terms


def _mean_r_bulk(eigs: np.ndarray, collapse_kramers: bool = False) -> float:
    vals = np.sort(np.real(eigs))
    if collapse_kramers and len(vals) % 2 == 0:
        # Check if spectrum is truly Kramers-doubled
        if float(np.max(np.abs(vals[1::2] - vals[0::2]))) < 1e-8:
            vals = vals[::2]
    lo = int(len(vals) * 0.15)
    hi = len(vals) - int(len(vals) * 0.15)
    b = vals[lo:hi]
    if len(b) < 4:
        return float("nan")
    s = np.diff(b)
    den = np.maximum(s[:-1], s[1:])
    num = np.minimum(s[:-1], s[1:])
    mask = den > 1e-12
    return float(np.mean(num[mask] / den[mask])) if np.any(mask) else float("nan")


# ----------------------------------------------------------------------
# OTOC, Coherence, Empirical RIP, and Sparse Recovery Solvers
# ----------------------------------------------------------------------


def _build_otoc_ops_sector(
    n_maj: int, basis_idx: np.ndarray, pos_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build disjoint parity-preserving Hermitian unitary operators W = i psi_0 psi_2, V = i psi_4 psi_6."""
    majs = build_majoranas(n_maj)
    fw, zw, aw = _pauli_mul(majs[0], majs[2])
    fv, zv, av = _pauli_mul(majs[4], majs[6])
    pw = (fw, zw, 1.0j * aw)
    pv = (fv, zv, 1.0j * av)
    W = _build_hamiltonian_sector_from_terms([pw], np.array([1.0]), basis_idx, pos_map)
    V = _build_hamiltonian_sector_from_terms([pv], np.array([1.0]), basis_idx, pos_map)
    return W, V


def _compute_otoc_from_eig(
    evals: np.ndarray, evecs: np.ndarray, W: np.ndarray, V: np.ndarray, t: float
) -> float:
    phases = np.exp(-1j * evals * t)
    # U(t) = evecs @ diag(phases) @ evecs^dag
    U = (evecs * phases[None, :]) @ evecs.conj().T
    Wt = U.conj().T @ W @ U
    # F(t) = (1/d) Re Tr(W(t) V W(t) V)
    prod = Wt @ V
    val = np.real(np.trace(prod @ prod)) / float(W.shape[0])
    return float(val)


def _sensing_metrics(
    A: np.ndarray, s_rip: int, rng: np.random.Generator, n_rip_trials: int = 350
) -> dict[str, float]:
    m, N = A.shape
    col_norms_sq = np.sum(np.abs(A) ** 2, axis=0)
    delta_1 = float(np.max(np.abs(col_norms_sq - 1.0)))
    # Normalized mutual coherence (guard zero columns for non-scrambling t=0 / diagonal Ising)
    col_norms = np.sqrt(col_norms_sq)
    nonzero_mask = col_norms > 1e-12
    n_dead_cols = int(np.sum(~nonzero_mask))
    if np.sum(nonzero_mask) < 2:
        mu = 1.0
    else:
        An = A[:, nonzero_mask] / col_norms[None, nonzero_mask]
        G = np.abs(An.conj().T @ An)
        np.fill_diagonal(G, 0.0)
        mu = float(np.max(G)) if n_dead_cols == 0 else 1.0
        mu_active = float(np.max(G))
    if n_dead_cols == 0:
        mu_active = mu
    mu_welch = math.sqrt((N - m) / (m * (N - 1)))

    # Tight frame check ||A A^dag - (N/m) I_m||_F / m
    aa_err = float(np.max(np.abs(A @ A.conj().T - (N / m) * np.eye(m))))

    # Empirical Monte Carlo RIP constant delta_s over random s-subsets
    eye_s = np.eye(s_rip, dtype=np.complex128)
    max_dev = 0.0
    sum_dev = 0.0
    for _ in range(n_rip_trials):
        S = rng.choice(N, size=s_rip, replace=False)
        AS = A[:, S]
        GS = AS.conj().T @ AS
        dev = float(np.max(np.abs(np.linalg.eigvalsh(GS) - 1.0)))
        if dev > max_dev:
            max_dev = dev
        sum_dev += dev

    return {
        "delta_1": round(delta_1, 5),
        "n_dead_cols": n_dead_cols,
        "mu_coherence": round(mu, 5),
        "mu_active_cols": round(mu_active, 5),
        "mu_welch": round(mu_welch, 5),
        "mu_over_welch": round(mu / mu_welch, 4),
        "tight_frame_max_err": float(f"{aa_err:.3e}"),
        "delta_s_emp_max": round(max_dev, 5),
        "delta_s_emp_mean": round(sum_dev / n_rip_trials, 5),
        "s_rip": s_rip,
    }


def _omp_batch(A: np.ndarray, s: int, n_signals: int, rng: np.random.Generator, tol: float = 1e-3) -> float:
    """Complex Orthogonal Matching Pursuit exact recovery fraction over n_signals random s-sparse signals."""
    m, N = A.shape
    col_norms = np.linalg.norm(A, axis=0)
    safe_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
    A_norm = A / safe_norms[None, :]
    dead = col_norms <= 1e-12

    success = 0
    for _ in range(n_signals):
        supp = rng.choice(N, size=s, replace=False)
        x_true = np.zeros(N, dtype=np.complex128)
        vals = (rng.standard_normal(s) + 1j * rng.standard_normal(s)) / math.sqrt(2.0)
        # Avoid tiny near-zero magnitudes that obscure support selection
        vals = np.where(np.abs(vals) < 0.2, vals / np.maximum(np.abs(vals), 1e-9) * 0.2, vals)
        x_true[supp] = vals
        y = A @ x_true

        r = y.copy()
        selected: list[int] = []
        used = dead.copy()
        for _step in range(s):
            corr = np.abs(A_norm.conj().T @ r)
            corr[used] = -1.0
            j = int(np.argmax(corr))
            if corr[j] < 0.0:
                break
            selected.append(j)
            used[j] = True
            AS = A[:, selected]
            coef, _, _, _ = np.linalg.lstsq(AS, y, rcond=None)
            r = y - AS @ coef
            if np.linalg.norm(r) <= 1e-10 * np.linalg.norm(y):
                break
        x_hat = np.zeros(N, dtype=np.complex128)
        if selected:
            AS = A[:, selected]
            coef, _, _, _ = np.linalg.lstsq(AS, y, rcond=None)
            x_hat[selected] = coef
        rel_err = float(np.linalg.norm(x_hat - x_true) / max(np.linalg.norm(x_true), 1e-12))
        if rel_err < tol:
            success += 1
    return success / float(n_signals)


def _admm_bp_batch(
    A: np.ndarray, s: int, n_signals: int, rng: np.random.Generator, tol: float = 1e-3
) -> float:
    """Exact complex l1 Basis Pursuit (min ||x||_1 s.t. Ax=y) via ADMM for tight/general frames."""
    m, N = A.shape
    rho = 1.0
    # Precompute projection matrix P = I - A^dag (A A^dag)^{-1} A (exact for full row rank A)
    gram_row = A @ A.conj().T
    pinv_A = A.conj().T @ np.linalg.inv(gram_row + 1e-12 * np.eye(m))
    success = 0
    for _ in range(n_signals):
        supp = rng.choice(N, size=s, replace=False)
        x_true = np.zeros(N, dtype=np.complex128)
        vals = (rng.standard_normal(s) + 1j * rng.standard_normal(s)) / math.sqrt(2.0)
        vals = np.where(np.abs(vals) < 0.2, vals / np.maximum(np.abs(vals), 1e-9) * 0.2, vals)
        x_true[supp] = vals
        y = A @ x_true
        z = np.zeros(N, dtype=np.complex128)
        u = np.zeros(N, dtype=np.complex128)
        thresh = 1.0 / rho
        for _it in range(350):
            v = z - u
            x = v + pinv_A @ (y - A @ v)
            w = x + u
            mag = np.abs(w)
            scale = np.maximum(0.0, 1.0 - thresh / np.maximum(mag, 1e-15))
            z = w * scale
            u = u + x - z
            if _it % 25 == 24 and float(np.linalg.norm(x - z)) < 1e-6 * max(float(np.linalg.norm(z)), 1.0):
                break
        rel_err = float(np.linalg.norm(z - x_true) / max(np.linalg.norm(x_true), 1e-12))
        if rel_err < tol:
            success += 1
    return success / float(n_signals)


def _iht_batch(A: np.ndarray, s: int, n_signals: int, rng: np.random.Generator, tol: float = 1e-3) -> float:
    """Normalized Iterative Hard Thresholding (NIHT) for complex s-sparse recovery."""
    m, N = A.shape
    op_norm_sq = float(np.max(np.linalg.eigvalsh(A @ A.conj().T)))
    step = 0.9 / max(op_norm_sq, 1e-12)
    success = 0
    for _ in range(n_signals):
        supp = rng.choice(N, size=s, replace=False)
        x_true = np.zeros(N, dtype=np.complex128)
        vals = (rng.standard_normal(s) + 1j * rng.standard_normal(s)) / math.sqrt(2.0)
        vals = np.where(np.abs(vals) < 0.2, vals / np.maximum(np.abs(vals), 1e-9) * 0.2, vals)
        x_true[supp] = vals
        y = A @ x_true
        x = np.zeros(N, dtype=np.complex128)
        yn = max(float(np.linalg.norm(y)), 1e-12)
        for _it in range(250):
            r = y - A @ x
            if float(np.linalg.norm(r)) < 1e-7 * yn:
                break
            g = x + step * (A.conj().T @ r)
            idx = np.argpartition(np.abs(g), -s)[-s:]
            x_new = np.zeros(N, dtype=np.complex128)
            x_new[idx] = g[idx]
            x = x_new
        rel_err = float(np.linalg.norm(x - x_true) / max(np.linalg.norm(x_true), 1e-12))
        if rel_err < tol:
            success += 1
    return success / float(n_signals)


def _build_full_unitary_from_sectors(
    ev_e: np.ndarray,
    vc_e: np.ndarray,
    ev_o: np.ndarray,
    vc_o: np.ndarray,
    even_idx: np.ndarray,
    odd_idx: np.ndarray,
    dim: int,
    t: float,
) -> np.ndarray:
    Ue = (vc_e * np.exp(-1j * ev_e * t)[None, :]) @ vc_e.conj().T
    Uo = (vc_o * np.exp(-1j * ev_o * t)[None, :]) @ vc_o.conj().T
    U = np.zeros((dim, dim), dtype=np.complex128)
    U[np.ix_(even_idx, even_idx)] = Ue
    U[np.ix_(odd_idx, odd_idx)] = Uo
    return U


def _balanced_row_mask(even_idx: np.ndarray, odd_idx: np.ndarray, m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    me = m // 2
    mo = m - me
    sel_e = rng.choice(even_idx, size=me, replace=False)
    sel_o = rng.choice(odd_idx, size=mo, replace=False)
    return np.sort(np.concatenate([sel_e, sel_o]))


def _haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    z = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = d / np.maximum(np.abs(d), 1e-15)
    return q * ph[None, :]


def _dft_unitary(dim: int) -> np.ndarray:
    idx = np.arange(dim)
    return np.exp(-2j * math.pi * np.outer(idx, idx) / dim) / math.sqrt(dim)


def _diagonal_ising_evals(nq: int, rng: np.random.Generator) -> np.ndarray:
    dim = 1 << nq
    idx = np.arange(dim, dtype=np.uint32)
    z_vals = np.empty((nq, dim), dtype=np.float64)
    for k in range(nq):
        z_vals[k] = np.where(((idx >> k) & 1) == 1, -1.0, 1.0)
    h = rng.standard_normal(nq)
    E = h @ z_vals
    for j in range(nq):
        for k in range(j + 1, nq):
            E += (rng.standard_normal() / math.sqrt(nq)) * (z_vals[j] * z_vals[k])
    return E


def _syk_sym_class_note(n_maj: int) -> str:
    """Altland-Zirnbauer symmetry class inside a fixed fermion-parity sector (Bott mod 8)."""
    mod = n_maj % 8
    if mod == 0:
        return "GOE (no Kramers; Bott mod 8 = 0)"
    if mod == 4:
        return "GSE (Kramers doublet; Bott mod 8 = 4)"
    return f"GUE (no Kramers; Bott mod 8 = {mod})"


def run_syk_sensing_suite(n_signals: int = 100, seed: int = 202604) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng_master = np.random.default_rng(seed)

    print("[SYK-RIP] Verifying exact Majorana Clifford algebra...", flush=True)
    clifford_checks = [_verify_majorana_algebra(n) for n in (4, 6, 8, 10)]

    configs = [
        {"n": 12, "s_list": [2, 4, 6, 8, 10, 12, 14], "s_rip": 4, "s_head": 8},
        {"n": 14, "s_list": [4, 8, 12, 16, 20, 24, 28], "s_rip": 6, "s_head": 16},
        {"n": 16, "s_list": [8, 14, 20, 26, 32, 40, 48], "s_rip": 8, "s_head": 32},
    ]
    p_keeps = [0.05, 0.15, 0.50, 1.00]
    times = [0.1, 0.5, 1.5, 3.0, 6.0]

    by_n: dict[str, Any] = {}
    for cfg in configs:
        n = cfg["n"]
        nq = n // 2
        N = 1 << nq
        m = N // 2
        s_list = cfg["s_list"]
        s_rip = cfg["s_rip"]
        s_head = cfg["s_head"]
        scale_A = math.sqrt(N / m)
        n_q4_total = math.comb(n, 4)
        n_q2_total = math.comb(n, 2)
        dense_complex_real_params = 2 * m * N
        dense_real_params = m * N

        print(f"[SYK-RIP] n={n} (N={N}, m={m}, C(n,4)={n_q4_total}, mN={dense_real_params})...", flush=True)
        even_idx, odd_idx, even_map, odd_map = _parity_split(n)
        rows = _balanced_row_mask(even_idx, odd_idx, m, seed=seed + n)
        W_e, V_e = _build_otoc_ops_sector(n, even_idx, even_map)
        terms_q4 = _precompute_q4_terms(n)

        # ---- Controls ----
        controls: dict[str, Any] = {}

        # 1. Dense Haar Unitary / Gaussian-equivalent tight frame
        rng_c = np.random.default_rng(seed + 100 * n + 1)
        U_haar = _haar_unitary(N, rng_c)
        A_haar = scale_A * U_haar[rows, :]
        # Also complex i.i.d. Gaussian sensing matrix (normalized columns)
        G_c = (rng_c.standard_normal((m, N)) + 1j * rng_c.standard_normal((m, N))) / math.sqrt(2.0 * m)
        ctrl_haar_met = _sensing_metrics(A_haar, s_rip, rng_c)
        ctrl_haar_rec = {str(s): round(_omp_batch(A_haar, s, n_signals, rng_c), 4) for s in s_list}
        ctrl_haar_iht = round(_iht_batch(A_haar, s_head, n_signals, rng_c), 4)
        ctrl_haar_bp = round(_admm_bp_batch(A_haar, s_head, 50, rng_c), 4)
        controls["dense_haar"] = {
            "real_params": dense_complex_real_params,
            "complex_entries": m * N,
            "metrics": ctrl_haar_met,
            "omp_recovery_by_s": ctrl_haar_rec,
            "iht_at_s_head": ctrl_haar_iht,
            "bp_admm_at_s_head_50sig": ctrl_haar_bp,
        }

        ctrl_gauss_met = _sensing_metrics(G_c, s_rip, rng_c)
        ctrl_gauss_rec = {str(s): round(_omp_batch(G_c, s, n_signals, rng_c), 4) for s in s_list}
        controls["dense_complex_gaussian"] = {
            "real_params": dense_complex_real_params,
            "complex_entries": m * N,
            "metrics": ctrl_gauss_met,
            "omp_recovery_by_s": ctrl_gauss_rec,
        }

        # 2. Subsampled DFT/FFT
        rng_d = np.random.default_rng(seed + 100 * n + 2)
        U_dft = _dft_unitary(N)
        dft_rows = rng_d.choice(N, size=m, replace=False)
        A_dft = scale_A * U_dft[dft_rows, :]
        controls["subsampled_dft"] = {
            "real_params": 0,
            "row_index_count": m,
            "metrics": _sensing_metrics(A_dft, s_rip, rng_d),
            "omp_recovery_by_s": {str(s): round(_omp_batch(A_dft, s, n_signals, rng_d), 4) for s in s_list},
            "iht_at_s_head": round(_iht_batch(A_dft, s_head, n_signals, rng_d), 4),
            "bp_admm_at_s_head_50sig": round(_admm_bp_batch(A_dft, s_head, 50, rng_d), 4),
        }

        # 3. Integrable Diagonal Ising Z-model (t = 3.0)
        rng_i = np.random.default_rng(seed + 100 * n + 3)
        E_ising = _diagonal_ising_evals(nq, rng_i)
        U_ising = np.diag(np.exp(-1j * E_ising * 3.0))
        A_ising = scale_A * U_ising[rows, :]
        # OTOC of diagonal Ising in even sector
        ev_is_e = E_ising[even_idx]
        otoc_ising = _compute_otoc_from_eig(ev_is_e, np.eye(len(even_idx), dtype=np.complex128), W_e, V_e, 3.0)
        controls["integrable_diagonal_ising_t3"] = {
            "real_params": nq + math.comb(nq, 2),
            "otoc_F_t3": round(otoc_ising, 5),
            "spectral_r_even": round(_mean_r_bulk(ev_is_e), 4),
            "metrics": _sensing_metrics(A_ising, s_rip, rng_i),
            "omp_recovery_by_s": {str(s): round(_omp_batch(A_ising, s, n_signals, rng_i), 4) for s in s_list},
            "iht_at_s_head": round(_iht_batch(A_ising, s_head, n_signals, rng_i), 4),
        }

        # 4. Integrable Free-Fermion q=2 SYK (t = 3.0)
        rng_q2 = np.random.default_rng(seed + 100 * n + 4)
        terms_q2 = _precompute_q2_terms(n)
        J_q2 = rng_q2.normal(0.0, math.sqrt(1.0 / n), size=len(terms_q2))
        Hq2_e = _build_hamiltonian_sector_from_terms(terms_q2, J_q2, even_idx, even_map)
        Hq2_o = _build_hamiltonian_sector_from_terms(terms_q2, J_q2, odd_idx, odd_map)
        ev2_e, vc2_e = np.linalg.eigh(Hq2_e)
        ev2_o, vc2_o = np.linalg.eigh(Hq2_o)
        U_q2 = _build_full_unitary_from_sectors(ev2_e, vc2_e, ev2_o, vc2_o, even_idx, odd_idx, N, 3.0)
        A_q2 = scale_A * U_q2[rows, :]
        otoc_q2 = _compute_otoc_from_eig(ev2_e, vc2_e, W_e, V_e, 3.0)
        controls["integrable_free_fermion_q2_t3"] = {
            "real_params": n_q2_total,
            "otoc_F_t3": round(otoc_q2, 5),
            "spectral_r_even": round(_mean_r_bulk(ev2_e, collapse_kramers=(n % 8 == 4)), 4),
            "metrics": _sensing_metrics(A_q2, s_rip, rng_q2),
            "omp_recovery_by_s": {str(s): round(_omp_batch(A_q2, s, n_signals, rng_q2), 4) for s in s_list},
            "iht_at_s_head": round(_iht_batch(A_q2, s_head, n_signals, rng_q2), 4),
            "bp_admm_at_s_head_50sig": round(_admm_bp_batch(A_q2, s_head, 50, rng_q2), 4),
        }

        # ---- Sparse & Full q=4 SYK-RIP Sweep ----
        syk_grid: dict[str, Any] = {}
        for p_keep in p_keeps:
            k_keep = max(1, int(round(p_keep * n_q4_total)))
            p_eff = k_keep / float(n_q4_total)
            # Standard SYK variance scaled by 1/p_eff so scrambling timescale stays O(1)
            j_std = math.sqrt(6.0 / (p_eff * (n**3)))
            rng_s = np.random.default_rng(seed + 1000 * n + int(round(p_keep * 100)))
            chosen = rng_s.choice(n_q4_total, size=k_keep, replace=False) if k_keep < n_q4_total else np.arange(n_q4_total)
            sel_terms = [terms_q4[int(idx)] for idx in chosen]
            coeffs = rng_s.normal(0.0, j_std, size=k_keep)

            H_e = _build_hamiltonian_sector_from_terms(sel_terms, coeffs, even_idx, even_map)
            H_o = _build_hamiltonian_sector_from_terms(sel_terms, coeffs, odd_idx, odd_map)
            ev_e, vc_e = np.linalg.eigh(H_e)
            ev_o, vc_o = np.linalg.eigh(H_o)
            # Verify exact energy unitarity via t=0 check
            r_even = _mean_r_bulk(ev_e, collapse_kramers=(n % 8 == 4))
            kramers_split = (
                float(np.max(np.abs(ev_e[1::2] - ev_e[0::2]))) if (n % 8 == 4 and len(ev_e) % 2 == 0) else 0.0
            )
            # Also check how many Majoranas appear at least once in chosen terms
            used_maj = set()
            all_combos = list(itertools.combinations(range(n), 4))
            for idx in chosen:
                used_maj.update(all_combos[int(idx)])

            # t = 0 sanity point
            U0 = _build_full_unitary_from_sectors(ev_e, vc_e, ev_o, vc_o, even_idx, odd_idx, N, 0.0)
            unit_err = float(np.max(np.abs(U0.conj().T @ U0 - np.eye(N))))
            A0 = scale_A * U0[rows, :]
            t0_met = _sensing_metrics(A0, s_rip, rng_s, n_rip_trials=80)

            by_t: dict[str, Any] = {}
            for t in times:
                U_t = _build_full_unitary_from_sectors(ev_e, vc_e, ev_o, vc_o, even_idx, odd_idx, N, t)
                A_t = scale_A * U_t[rows, :]
                otoc_f = _compute_otoc_from_eig(ev_e, vc_e, W_e, V_e, t)
                # Average OTOC over 3 realizations for stability on sparse p_keep
                otoc_list = [otoc_f]
                for extra in range(2):
                    re_rng = np.random.default_rng(seed + 50000 + 1000 * n + int(p_keep * 100) + extra)
                    ch_e = re_rng.choice(n_q4_total, size=k_keep, replace=False) if k_keep < n_q4_total else np.arange(n_q4_total)
                    st_e = [terms_q4[int(idx)] for idx in ch_e]
                    co_e = re_rng.normal(0.0, j_std, size=k_keep)
                    He_x = _build_hamiltonian_sector_from_terms(st_e, co_e, even_idx, even_map)
                    ev_x, vc_x = np.linalg.eigh(He_x)
                    otoc_list.append(_compute_otoc_from_eig(ev_x, vc_x, W_e, V_e, t))
                met = _sensing_metrics(A_t, s_rip, rng_s)
                rec_by_s = {str(s): round(_omp_batch(A_t, s, n_signals, rng_s), 4) for s in s_list}
                t_entry: dict[str, Any] = {
                    "otoc_F_mean3": round(float(np.mean(otoc_list)), 5),
                    "otoc_C_comm_sq": round(float(2.0 * (1.0 - np.mean(otoc_list))), 5),
                    "metrics": met,
                    "omp_recovery_by_s": rec_by_s,
                    "omp_mean_recovery": round(float(np.mean(list(rec_by_s.values()))), 4),
                }
                if abs(t - 3.0) < 1e-9:
                    t_entry["iht_at_s_head"] = round(_iht_batch(A_t, s_head, n_signals, rng_s), 4)
                    t_entry["bp_admm_at_s_head_50sig"] = round(_admm_bp_batch(A_t, s_head, 50, rng_s), 4)
                    # Recovery match vs dense Haar at s_head and mean across s_list
                    haar_mean = float(np.mean(list(ctrl_haar_rec.values())))
                    t_entry["mean_recovery_minus_haar"] = round(t_entry["omp_mean_recovery"] - haar_mean, 4)
                by_t[f"{t:.1f}"] = t_entry

            syk_grid[f"{p_keep:.2f}"] = {
                "p_keep": p_keep,
                "k_terms": k_keep,
                "n_q4_total": n_q4_total,
                "active_majoranas": len(used_maj),
                "compression_vs_dense_real_mN": round(dense_real_params / k_keep, 2),
                "compression_vs_dense_complex_2mN": round(dense_complex_real_params / k_keep, 2),
                "spectral_r_even": round(r_even, 4),
                "kramers_max_split": kramers_split,
                "unitarity_err_t0": unit_err,
                "t0_metrics": t0_met,
                "by_t": by_t,
            }
            t3 = by_t["3.0"]
            print(
                f"  p={p_keep:.2f} (k={k_keep:4d}, {dense_real_params/k_keep:6.1f}x vs mN, "
                f"maj={len(used_maj)}/{n}, <r>={r_even:.3f}) | "
                f"t=3.0 OTOC={t3['otoc_F_mean3']:+.3f} mu={t3['metrics']['mu_coherence']:.3f} "
                f"d_s={t3['metrics']['delta_s_emp_max']:.3f} rec_mean={t3['omp_mean_recovery']:.3f}",
                flush=True,
            )

        by_n[str(n)] = {
            "n_maj": n,
            "N_hilbert": N,
            "m_meas": m,
            "sym_class_note": _syk_sym_class_note(n),
            "s_list": s_list,
            "s_rip": s_rip,
            "s_head": s_head,
            "n_signals_per_cell": n_signals,
            "dense_real_mN_params": dense_real_params,
            "dense_complex_2mN_params": dense_complex_real_params,
            "controls": controls,
            "syk_by_p_keep": syk_grid,
        }

    # ---- High-dim single-sector confirmation: n = 18 even parity sector (N_eff = 256, m = 128) ----
    print("[SYK-RIP] Running n=18 pure even-parity sector confirmation (N_eff=256, m=128)...", flush=True)
    n18 = 18
    even18, _, emap18, _ = _parity_split(n18)
    N18 = len(even18)  # 256
    m18 = N18 // 2     # 128
    terms18 = _precompute_q4_terms(n18)
    n_q4_18 = len(terms18)  # 3060
    W18, V18 = _build_otoc_ops_sector(n18, even18, emap18)
    rng18 = np.random.default_rng(seed + 1818)
    rows18 = rng18.choice(N18, size=m18, replace=False)
    s18_list = [8, 16, 24, 32, 40]
    scale18 = math.sqrt(N18 / m18)
    # Dense Haar baseline in N_eff=256
    A18_haar = scale18 * _haar_unitary(N18, rng18)[rows18, :]
    n18_res: dict[str, Any] = {
        "n_maj": 18,
        "sector": "even_parity_only",
        "sym_class_note": _syk_sym_class_note(n18),
        "N_sector": N18,
        "m_meas": m18,
        "n_q4_total": n_q4_18,
        "dense_real_mN_params": m18 * N18,
        "dense_complex_2mN_params": 2 * m18 * N18,
        "dense_haar": {
            "metrics": _sensing_metrics(A18_haar, 8, rng18),
            "omp_recovery_by_s": {str(s): round(_omp_batch(A18_haar, s, n_signals, rng18), 4) for s in s18_list},
        },
        "syk_t3_by_p": {},
    }
    for p_keep in (0.05, 0.15):
        k_keep = max(1, int(round(p_keep * n_q4_18)))
        p_eff = k_keep / float(n_q4_18)
        j_std = math.sqrt(6.0 / (p_eff * (n18**3)))
        ch = rng18.choice(n_q4_18, size=k_keep, replace=False)
        sel_t = [terms18[int(i)] for i in ch]
        co = rng18.normal(0.0, j_std, size=k_keep)
        H18 = _build_hamiltonian_sector_from_terms(sel_t, co, even18, emap18)
        ev18, vc18 = np.linalg.eigh(H18)
        U18 = (vc18 * np.exp(-1j * ev18 * 3.0)[None, :]) @ vc18.conj().T
        A18 = scale18 * U18[rows18, :]
        otoc18 = _compute_otoc_from_eig(ev18, vc18, W18, V18, 3.0)
        n18_res["syk_t3_by_p"][f"{p_keep:.2f}"] = {
            "k_terms": k_keep,
            "compression_vs_dense_real_mN": round((m18 * N18) / k_keep, 2),
            "compression_vs_dense_complex_2mN": round((2 * m18 * N18) / k_keep, 2),
            "spectral_r_even": round(_mean_r_bulk(ev18), 4),
            "otoc_F_t3": round(otoc18, 5),
            "metrics": _sensing_metrics(A18, 8, rng18),
            "omp_recovery_by_s": {str(s): round(_omp_batch(A18, s, n_signals, rng18), 4) for s in s18_list},
        }
        r_info = n18_res["syk_t3_by_p"][f"{p_keep:.2f}"]
        print(
            f"  [n=18 even] p={p_keep:.2f} (k={k_keep}, {r_info['compression_vs_dense_real_mN']}x vs mN, "
            f"<r>={r_info['spectral_r_even']:.3f}, OTOC={otoc18:+.3f}) "
            f"mu={r_info['metrics']['mu_coherence']:.3f} d_s={r_info['metrics']['delta_s_emp_max']:.3f}",
            flush=True,
        )

    return {
        "experiment": "SYK_RIP_Fast_Scrambling_Sparse_Sensing",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "clifford_majorana_checks": clifford_checks,
        "by_n": by_n,
        "n18_pure_even_sector": n18_res,
    }


if __name__ == "__main__":
    res = run_syk_sensing_suite(n_signals=100)
    out = Path(__file__).parent / "syk_sensing_results.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[SYK-RIP] Saved {out} in {res['elapsed_sec']}s")
