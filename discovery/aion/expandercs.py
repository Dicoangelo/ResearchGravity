#!/usr/bin/env python3
"""ExpanderCS: Blueprint #2 Ramanujan/Biregular Expander Compressed Sensing Codec.

Unifies binary qLDPC/LDPC sparse parity-check matrices H in {0, 1}^{m x n} with
continuous compressed-sensing (CS) measurement matrices Phi in R^{m x n} supported
on the exact same left-d-regular biregular expander graph:
  - Binary syndrome:  s = H @ e (mod 2)          (support/parity error detection)
  - Analog syndrome:  y = Phi @ delta + noise    (sparse real delta recovery)

Includes:
  1. Biregular expander constructor with spectral-gap and small-set expansion
     diagnostics against the bipartite Ramanujan bound sqrt(d_L - 1) + sqrt(d_R - 1)
     and standard regular Ramanujan bound 2 * sqrt(d - 1).
  2. Equal-sparsity random sparse baseline and dense Gaussian CS baseline.
  3. Three recovery decoders:
     - Exact l1 Basis Pursuit via SciPy HiGHS linear programming
     - Normalized Iterative Hard Thresholding (NIHT / IHT)
     - Expander Matching Pursuit (EMP, median-of-measurements peeling inspired
       by Berinde-Gilbert-Indyk-Karloff-Strauss RIP-1 recovery)
  4. Coupled GF(2) + analog syndrome decoder for sparse invariant delta vectors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from scipy.optimize import linprog


@dataclass
class ExpanderSpec:
    """Metadata and measured expansion diagnostics for a biregular expander matrix."""

    m: int
    n: int
    d_deg: int
    construction: str
    max_right_deg: int
    min_right_deg: int
    mean_right_deg: float
    sigma_1: float
    sigma_2: float
    ramanujan_bipartite_bound: float
    ramanujan_regular_bound: float
    spectral_gap_ratio: float
    min_expansion_ratio_k2: float
    min_expansion_ratio_k3: float
    is_unique_neighbor_k2: bool


def _is_prime(x: int) -> bool:
    if x < 2:
        return False
    if x % 2 == 0:
        return x == 2
    d = 3
    while d * d <= x:
        if x % d == 0:
            return False
        d += 2
    return True


def build_biregular_expander(
    m: int,
    n: int,
    d_deg: int = 6,
    seed: int = 20261222,
    construction: str = "algebraic_biregular",
) -> np.ndarray:
    """Build a left-d_deg-regular bipartite adjacency matrix H in {0, 1}^{m x n}.

    Constructions:
      - 'algebraic_biregular': deterministic quadratic-affine progressive edge
        placement designed to minimize 4-cycles (girth >= 6 when feasible) while
        keeping right degrees tightly balanced (nearly biregular).
      - 'random_biregular': randomized balanced biregular stub pairing avoiding
        parallel edges and minimizing 4-cycle overlaps over candidate draws.
    """
    if m < 2 or n < 2:
        raise ValueError(f"Expected m, n >= 2, got m={m}, n={n}")
    if d_deg < 1 or d_deg >= m:
        raise ValueError(f"Expected 1 <= d_deg < m ({m}), got d_deg={d_deg}")

    rng = np.random.default_rng(seed)

    if construction == "random_biregular":
        # Pick best of 8 balanced stub-matching candidates maximizing sigma_1 - sigma_2
        best_H: np.ndarray | None = None
        best_score = -1e18
        total_edges = n * d_deg
        base_r = np.arange(total_edges, dtype=np.int64) % m
        for _ in range(8):
            H = np.zeros((m, n), dtype=np.uint8)
            col_counts = np.zeros(n, dtype=np.int64)
            row_pool = base_r.copy()
            rng.shuffle(row_pool)
            ok = True
            # Greedy collision-free assignment column by column
            used_rows_by_col: list[set[int]] = [set() for _ in range(n)]
            for col in range(n):
                need = d_deg
                chosen: list[int] = []
                # Sample from least-loaded rows first for near-exact biregularity
                row_loads = H.sum(axis=1)
                order = np.argsort(row_loads + rng.uniform(0.0, 0.25, size=m), kind="mergesort")
                for r in order:
                    ri = int(r)
                    if ri not in used_rows_by_col[col]:
                        chosen.append(ri)
                        used_rows_by_col[col].add(ri)
                        if len(chosen) == need:
                            break
                if len(chosen) < need:
                    ok = False
                    break
                for ri in chosen:
                    H[ri, col] = 1
                col_counts[col] = len(chosen)
            if not ok:
                continue
            # Minimize maximum pairwise column overlap (4-cycles) and second singular value
            gram = (H.T.astype(np.int64) @ H.astype(np.int64))
            np.fill_diagonal(gram, 0)
            max_ov = int(np.max(gram))
            sv = np.linalg.svd(H.astype(np.float64), compute_uv=False)
            sig2 = float(sv[1]) if sv.size > 1 else 0.0
            score = -sig2 - 0.5 * max_ov
            if score > best_score:
                best_score = score
                best_H = H
        if best_H is None:
            raise RuntimeError("Failed to construct random_biregular expander")
        return best_H

    if construction != "algebraic_biregular":
        raise ValueError(f"Unknown construction: {construction}")

    # Algebraic progressive-edge-growth (PEG) / affine modular lift:
    # Split m rows into d_deg balanced buckets when possible, mapping each column j
    # through coprime affine strides and breaking any 4-cycle by choosing the
    # minimum-overlap, minimum-load row inside the bucket.
    H = np.zeros((m, n), dtype=np.uint8)
    row_loads = np.zeros(m, dtype=np.int64)
    # Use a prime > max(m, n) for pseudo-random coprime affine hashing
    p_mod = max(m, n) + 1
    while not _is_prime(p_mod):
        p_mod += 1
    a_coeffs = [int(rng.integers(1, p_mod)) for _ in range(d_deg)]
    b_coeffs = [int(rng.integers(0, p_mod)) for _ in range(d_deg)]
    if d_deg >= 2:
        # Ensure distinct leading slopes
        for i in range(1, d_deg):
            while a_coeffs[i] in a_coeffs[:i]:
                a_coeffs[i] = (a_coeffs[i] % (p_mod - 1)) + 1

    # Overlap tracker: gram[j1, j2] counts shared check rows (4-cycles)
    row_members: list[list[int]] = [[] for _ in range(m)]
    for j in range(n):
        used_rows: set[int] = set()
        neighbor_hits: dict[int, int] = {}
        for l_idx in range(d_deg):
            # Affine candidate base + bucket affinity for tight girth and spectral gap
            target = ((a_coeffs[l_idx] * (j + 1) + b_coeffs[l_idx]) % p_mod) % m
            if d_deg <= m // 2:
                # Cycle through local candidates around target to minimize 4-cycles & row imbalance
                cands = [(target + off) % m for off in range(m)]
                best_r = -1
                best_key: tuple[int, int, int, int] | None = None
                for off, r in enumerate(cands):
                    if r in used_rows:
                        continue
                    # Max pairwise column overlap if connecting j to r (prevents large overlaps / 4-cycles)
                    max_ov_r = max((neighbor_hits.get(prev_j, 0) + 1 for prev_j in row_members[r]), default=0)
                    four_cyc = sum(neighbor_hits.get(prev_j, 0) for prev_j in row_members[r])
                    # Prefer lowest max overlap, lowest 4-cycle count, balanced row load, then affine slot
                    key = (max_ov_r, four_cyc, int(row_loads[r]), off)
                    if best_key is None or key < best_key:
                        best_key = key
                        best_r = r
                        if key[0] <= 1 and key[1] == 0 and row_loads[r] <= (j * d_deg) // m:
                            break
                chosen_r = best_r
            else:
                chosen_r = target
                while chosen_r in used_rows:
                    chosen_r = (chosen_r + 1) % m
            H[chosen_r, j] = 1
            used_rows.add(chosen_r)
            row_loads[chosen_r] += 1
            for prev_j in row_members[chosen_r]:
                neighbor_hits[prev_j] = neighbor_hits.get(prev_j, 0) + 1
            row_members[chosen_r].append(j)
    return H


def build_signed_expander_matrix(H_bin: np.ndarray, seed: int = 20261222) -> np.ndarray:
    """Lift binary expander H in {0, 1}^{m x n} to signed RIP matrix Phi in R^{m x n}.

    Preserves exact qLDPC parity support: Phi[i, j] = s_ij / sqrt(d_j) if H[i, j] == 1
    else 0, with balanced Rademacher signs s_ij in {-1, +1}.
    """
    H = (np.asarray(H_bin, dtype=np.uint8) & 1)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=H.shape)
    Phi = H.astype(np.float64) * signs
    col_nnz = np.maximum(H.sum(axis=0).astype(np.float64), 1.0)
    Phi /= np.sqrt(col_nnz)[None, :]
    return Phi


def build_dense_gaussian_matrix(m: int, n: int, seed: int = 20261222) -> np.ndarray:
    """Standard dense i.i.d. Gaussian CS measurement matrix scaled to E[||col||_2^2] = 1."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((m, n)) / math.sqrt(float(m))


def build_random_sparse_matrix(
    m: int, n: int, d_deg: int = 6, seed: int = 20261222
) -> np.ndarray:
    """Unstructured random sparse Rademacher matrix with equal column degree d_deg."""
    rng = np.random.default_rng(seed)
    Phi = np.zeros((m, n), dtype=np.float64)
    scale = 1.0 / math.sqrt(float(d_deg))
    for j in range(n):
        rows = rng.choice(m, size=d_deg, replace=False)
        Phi[rows, j] = rng.choice(np.array([-scale, scale], dtype=np.float64), size=d_deg)
    return Phi


def analyze_expander(H_bin: np.ndarray, construction: str = "algebraic_biregular") -> ExpanderSpec:
    """Compute exact spectral gap and small-set lossless expansion diagnostics."""
    H = (np.asarray(H_bin, dtype=np.uint8) & 1)
    m, n = H.shape
    col_degs = H.sum(axis=0)
    row_degs = H.sum(axis=1)
    d_deg = int(col_degs[0])
    d_r_mean = float(np.mean(row_degs))
    sv = np.linalg.svd(H.astype(np.float64), compute_uv=False)
    sig1 = float(sv[0]) if sv.size else 0.0
    sig2 = float(sv[1]) if sv.size > 1 else 0.0
    ram_bip = math.sqrt(max(d_deg - 1, 0)) + math.sqrt(max(d_r_mean - 1.0, 0.0))
    ram_reg = 2.0 * math.sqrt(max(d_deg - 1, 0))
    gap_ratio = (sig1 - sig2) / sig1 if sig1 > 0 else 0.0

    # Exact expansion check on all pairs (k=2) and sampled triples (k=3)
    min_exp_k2 = 1.0
    unique_k2 = True
    # Use gram matrix for fast exact pairwise neighborhood size: |Gamma({i,j})| = d_i + d_j - gram[i,j]
    gram = H.T.astype(np.int64) @ H.astype(np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            union_sz = int(col_degs[i] + col_degs[j] - gram[i, j])
            ratio = union_sz / float(col_degs[i] + col_degs[j])
            if ratio < min_exp_k2:
                min_exp_k2 = ratio
            if int(gram[i, j]) >= min(int(col_degs[i]), int(col_degs[j])):
                unique_k2 = False

    rng = np.random.default_rng(12345)
    min_exp_k3 = 1.0
    n_samples = min(600, math.comb(n, 3)) if n >= 3 else 0
    if n >= 3 and math.comb(n, 3) <= 600:
        triples = list(combinations(range(n), 3))
    else:
        triples = [tuple(int(x) for x in rng.choice(n, size=3, replace=False)) for _ in range(n_samples)]
    for i, j, k in triples:
        nb = (H[:, i] + H[:, j] + H[:, k]) > 0
        denom = float(col_degs[i] + col_degs[j] + col_degs[k])
        ratio = float(np.sum(nb)) / denom if denom > 0 else 0.0
        if ratio < min_exp_k3:
            min_exp_k3 = ratio

    return ExpanderSpec(
        m=m,
        n=n,
        d_deg=d_deg,
        construction=construction,
        max_right_deg=int(np.max(row_degs)),
        min_right_deg=int(np.min(row_degs)),
        mean_right_deg=round(d_r_mean, 4),
        sigma_1=round(sig1, 6),
        sigma_2=round(sig2, 6),
        ramanujan_bipartite_bound=round(ram_bip, 6),
        ramanujan_regular_bound=round(ram_reg, 6),
        spectral_gap_ratio=round(gap_ratio, 6),
        min_expansion_ratio_k2=round(min_exp_k2, 6),
        min_expansion_ratio_k3=round(min_exp_k3, 6),
        is_unique_neighbor_k2=unique_k2,
    )


def estimate_rip2_constant(
    Phi: np.ndarray, k_sparse: int, n_trials: int = 300, seed: int = 777
) -> dict[str, float]:
    """Empirical lower/upper RIP-2 restricted isometry estimate on random k-sparse vectors."""
    _, n = Phi.shape
    rng = np.random.default_rng(seed)
    ratios = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        idx = rng.choice(n, size=min(k_sparse, n), replace=False)
        x = np.zeros(n, dtype=np.float64)
        x[idx] = rng.standard_normal(len(idx))
        norm_sq = float(np.dot(x, x))
        y = Phi[:, idx] @ x[idx]
        ratios[t] = float(np.dot(y, y)) / max(norm_sq, 1e-18)
    delta_emp = float(max(abs(np.min(ratios) - 1.0), abs(np.max(ratios) - 1.0)))
    # Also compute mutual coherence mu = max_{i!=j} |<phi_i, phi_j>| / (||phi_i|| ||phi_j||)
    norms = np.linalg.norm(Phi, axis=0)
    P_norm = Phi / np.maximum(norms[None, :], 1e-12)
    gram = np.abs(P_norm.T @ P_norm)
    np.fill_diagonal(gram, 0.0)
    coherence = float(np.max(gram))
    return {
        "ratio_min": round(float(np.min(ratios)), 6),
        "ratio_max": round(float(np.max(ratios)), 6),
        "ratio_p05": round(float(np.percentile(ratios, 5)), 6),
        "ratio_p95": round(float(np.percentile(ratios, 95)), 6),
        "delta_empirical": round(delta_emp, 6),
        "mutual_coherence": round(coherence, 6),
    }


def _hard_threshold(v: np.ndarray, k_sparse: int) -> np.ndarray:
    """Keep the k_sparse largest-magnitude entries of v, zeroing the rest."""
    out = np.zeros_like(v)
    if k_sparse <= 0:
        return out
    if k_sparse >= v.size:
        return v.copy()
    idx = np.argpartition(np.abs(v), -k_sparse)[-k_sparse:]
    out[idx] = v[idx]
    return out


def _validate_cs_inputs(
    Phi: np.ndarray,
    y: np.ndarray,
    k_sparse: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Validate matrix Phi, observation vector y, and optional sparsity k_sparse."""
    Phi_arr = np.asarray(Phi, dtype=np.float64)
    if Phi_arr.ndim != 2 or Phi_arr.shape[0] < 1 or Phi_arr.shape[1] < 1:
        raise ValueError(f"Phi must be a non-empty 2D matrix, got shape {Phi_arr.shape}")
    if not np.all(np.isfinite(Phi_arr)):
        raise ValueError("Phi contains NaN or Inf values")
    m, n = Phi_arr.shape
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.size != m:
        raise ValueError(f"y length {y_arr.size} does not match Phi rows m={m}")
    y_vec = y_arr.reshape(m)
    if not np.all(np.isfinite(y_vec)):
        raise ValueError("y contains NaN or Inf values")
    if k_sparse is not None:
        if isinstance(k_sparse, bool) or not isinstance(k_sparse, (int, np.integer)):
            raise ValueError(f"k_sparse must be an integer, got {k_sparse!r}")
        if int(k_sparse) < 0 or int(k_sparse) > n:
            raise ValueError(f"k_sparse must be in [0, {n}], got {k_sparse!r}")
    return Phi_arr, y_vec, m, n


def recover_iht(
    Phi: np.ndarray,
    y: np.ndarray,
    k_sparse: int,
    max_iters: int = 120,
    tol: float = 1e-7,
) -> np.ndarray:
    """Normalized Iterative Hard Thresholding (NIHT) with active-support debiasing."""
    Phi, y_vec, m, n = _validate_cs_inputs(Phi, y, k_sparse=k_sparse)
    if k_sparse == 0:
        return np.zeros(n, dtype=np.float64)
    x = np.zeros(n, dtype=np.float64)
    sv_max = float(np.linalg.norm(Phi, ord=2))
    mu_safe = 0.85 / max(sv_max * sv_max, 1e-12)
    res = y_vec.copy()
    y_norm = max(float(np.linalg.norm(y_vec)), 1e-12)
    best_x = x.copy()
    best_res_sq = float(np.dot(res, res))

    for _ in range(max_iters):
        if math.sqrt(max(float(np.dot(res, res)), 0.0)) <= tol * y_norm:
            break
        grad = Phi.T @ res
        # Standard Blumensath-Davies NIHT step on union of active support and top gradient indices
        supp = np.flatnonzero(x)
        if supp.size == 0:
            g_supp = np.argpartition(np.abs(grad), -min(k_sparse, n))[-min(k_sparse, n):]
        else:
            g_supp = supp
        g_s = grad[g_supp]
        p_s = Phi[:, g_supp] @ g_s
        denom = float(np.dot(p_s, p_s))
        mu_niht = float(np.dot(g_s, g_s)) / denom if denom > 1e-14 else mu_safe
        # Try normalized step, full unit step, and spectral-safe step (pure HTP/NIHT family)
        cand_best: np.ndarray | None = None
        cand_res: np.ndarray | None = None
        cand_sq = float("inf")
        for mu in (mu_niht, 1.0, mu_safe, 0.5):
            xc = _hard_threshold(x + mu * grad, k_sparse)
            supp_new = np.flatnonzero(xc)
            if 0 < supp_new.size <= m:
                sol, _, _, _ = np.linalg.lstsq(Phi[:, supp_new], y_vec, rcond=None)
                xc = np.zeros(n, dtype=np.float64)
                xc[supp_new] = sol
            rc = y_vec - Phi @ xc
            rsq = float(np.dot(rc, rc))
            if rsq < cand_sq:
                cand_sq = rsq
                cand_best = xc
                cand_res = rc
        if cand_best is None or cand_res is None:
            break
        if cand_sq < best_res_sq:
            best_res_sq = cand_sq
            best_x = cand_best.copy()
        if np.linalg.norm(cand_best - x) <= tol * max(1.0, float(np.linalg.norm(cand_best))):
            x = cand_best
            res = cand_res
            break
        x = cand_best
        res = cand_res
    return best_x


def recover_l1_bp(
    Phi: np.ndarray,
    y: np.ndarray,
    noise_eps: float = 0.0,
) -> np.ndarray:
    """Exact Basis Pursuit (min ||x||_1 s.t. Phi x = y, or BPDN box relaxation) via HiGHS LP."""
    Phi, y_vec, m, n = _validate_cs_inputs(Phi, y)
    if not isinstance(noise_eps, (int, float)) or not math.isfinite(noise_eps) or noise_eps < 0.0:
        raise ValueError(f"noise_eps must be finite and >= 0, got {noise_eps!r}")
    # Split x = u - v, u >= 0, v >= 0, minimize sum(u + v)
    c = np.ones(2 * n, dtype=np.float64)
    if noise_eps <= 0.0:
        A_eq = np.hstack([Phi, -Phi])
        res = linprog(c, A_eq=A_eq, b_eq=y_vec, bounds=(0.0, None), method="highs")
    else:
        # l_inf residual relaxation |Phi (u - v) - y|_inf <= noise_eps (exact LP!)
        A_pos = np.hstack([Phi, -Phi])
        A_ub = np.vstack([A_pos, -A_pos])
        b_ub = np.concatenate([y_vec + noise_eps, -y_vec + noise_eps])
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, None), method="highs")
    if not res.success or res.x is None:
        # Safe pseudoinverse fallback if infeasible under tight tolerance
        sol, _, _, _ = np.linalg.lstsq(Phi, y_vec, rcond=None)
        return sol
    return res.x[:n] - res.x[n:]


def recover_emp(
    Phi_signed: np.ndarray,
    y: np.ndarray,
    k_sparse: int,
    max_iters: int = 30,
) -> np.ndarray:
    """Expander Matching Pursuit (median-of-measurements sparse recovery).

    Exploits the exact sparse bipartite support of Phi_signed: each coordinate j
    observes d_deg signed measurements s_ij * r_i / w_ij, so the median is robust
    to collisions on non-unique expander neighbors.
    """
    Phi_signed, y_vec, m, n = _validate_cs_inputs(Phi_signed, y, k_sparse=k_sparse)
    if k_sparse == 0:
        return np.zeros(n, dtype=np.float64)
    x = np.zeros(n, dtype=np.float64)
    res = y_vec.copy()
    nbr_rows = [np.flatnonzero(np.abs(Phi_signed[:, j]) > 1e-12) for j in range(n)]
    nbr_vals = [Phi_signed[nbr_rows[j], j] for j in range(n)]
    y_norm = max(float(np.linalg.norm(y_vec)), 1e-12)

    for _ in range(max_iters):
        if np.linalg.norm(res) <= 1e-7 * y_norm:
            break
        est = np.zeros(n, dtype=np.float64)
        for j in range(n):
            rows = nbr_rows[j]
            if rows.size == 0:
                continue
            ratios = res[rows] / nbr_vals[j]
            est[j] = float(np.median(ratios))
        # Candidate support from current x plus top residual median estimates
        cand = _hard_threshold(x + est, min(2 * k_sparse, n))
        supp = np.flatnonzero(cand)
        if supp.size == 0:
            break
        sol, _, _, _ = np.linalg.lstsq(Phi_signed[:, supp], y_vec, rcond=None)
        x_full = np.zeros(n, dtype=np.float64)
        x_full[supp] = sol
        x_new = _hard_threshold(x_full, k_sparse)
        supp_final = np.flatnonzero(x_new)
        if 0 < supp_final.size <= m:
            sol2, _, _, _ = np.linalg.lstsq(Phi_signed[:, supp_final], y_vec, rcond=None)
            x_new = np.zeros(n, dtype=np.float64)
            x_new[supp_final] = sol2
        res_new = y_vec - Phi_signed @ x_new
        if float(np.dot(res_new, res_new)) >= float(np.dot(res, res)) - 1e-14:
            break
        x = x_new
        res = res_new
    return x


def gf2_syndrome_check(H_bin: np.ndarray, binary_state: np.ndarray) -> np.ndarray:
    """Compute binary qLDPC/LDPC syndrome s = H @ state (mod 2)."""
    H = (np.asarray(H_bin, dtype=np.uint8) & 1)
    v = (np.asarray(binary_state, dtype=np.uint8) & 1).reshape(H.shape[1])
    return (H @ v) & 1


def css_dual_recover(
    H_bin: np.ndarray,
    Phi_signed: np.ndarray,
    y_analog: np.ndarray,
    binary_syndrome_ref: np.ndarray,
    binary_observed: np.ndarray,
    k_sparse: int,
    noise_eps: float = 0.0,
) -> dict[str, Any]:
    """Dual qLDPC + ExpanderCS recovery: detects parity drift AND reconstructs sparse delta."""
    obs_syn = gf2_syndrome_check(H_bin, binary_observed)
    ref_syn = (np.asarray(binary_syndrome_ref, dtype=np.uint8) & 1).reshape(obs_syn.shape)
    syn_diff = obs_syn ^ ref_syn
    parity_violation = bool(np.any(syn_diff))

    delta_l1 = recover_l1_bp(Phi_signed, y_analog, noise_eps=noise_eps)
    delta_iht = recover_iht(Phi_signed, y_analog, k_sparse=k_sparse)
    # Pick candidate with smaller analog residual and better sparsity
    r_l1 = float(np.linalg.norm(y_analog - Phi_signed @ delta_l1))
    r_iht = float(np.linalg.norm(y_analog - Phi_signed @ delta_iht))
    delta_hat = delta_l1 if r_l1 <= r_iht * 1.05 else delta_iht
    return {
        "parity_violation_detected": parity_violation,
        "syndrome_weight": int(np.sum(syn_diff)),
        "delta_hat": delta_hat,
        "residual_l2": min(r_l1, r_iht),
        "method_selected": "l1_bp" if delta_hat is delta_l1 else "niht",
    }


def benchmark_expander_vs_baselines(
    m: int = 28,
    n: int = 64,
    d_deg: int = 6,
    sparsities: tuple[int, ...] = (3, 5, 8, 12),
    trials: int = 40,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Compare algebraic ExpanderCS vs random sparse (d_deg=6) vs dense Gaussian."""
    H_alg = build_biregular_expander(m, n, d_deg=d_deg, seed=seed, construction="algebraic_biregular")
    Phi_exp = build_signed_expander_matrix(H_alg, seed=seed + 1)
    Phi_rsp = build_random_sparse_matrix(m, n, d_deg=d_deg, seed=seed + 2)
    Phi_gau = build_dense_gaussian_matrix(m, n, seed=seed + 3)

    spec = analyze_expander(H_alg, construction="algebraic_biregular")
    rng = np.random.default_rng(seed + 10)
    matrices = {
        "expander_cs_l1": (Phi_exp, "l1"),
        "expander_cs_niht": (Phi_exp, "iht"),
        "expander_cs_emp": (Phi_exp, "emp"),
        "random_sparse_d6_l1": (Phi_rsp, "l1"),
        "dense_gaussian_l1": (Phi_gau, "l1"),
    }

    sweep: dict[str, Any] = {}
    for k_sp in sparsities:
        res_k: dict[str, Any] = {}
        # Generate shared sparse test vectors so every matrix sees identical deltas
        xs: list[np.ndarray] = []
        supps: list[set[int]] = []
        for _ in range(trials):
            supp = rng.choice(n, size=k_sp, replace=False)
            x = np.zeros(n, dtype=np.float64)
            x[supp] = rng.choice(np.array([-1.0, 1.0]), size=k_sp) * rng.uniform(0.5, 2.0, size=k_sp)
            xs.append(x)
            supps.append(set(int(s) for s in supp))

        for name, (Phi, solver) in matrices.items():
            errs: list[float] = []
            exact_ok = 0
            f1s: list[float] = []
            for x, true_supp in zip(xs, supps):
                y = Phi @ x
                if solver == "l1":
                    x_hat = recover_l1_bp(Phi, y)
                elif solver == "iht":
                    x_hat = recover_iht(Phi, y, k_sparse=k_sp)
                else:
                    x_hat = recover_emp(Phi, y, k_sparse=k_sp)
                rel = float(np.linalg.norm(x_hat - x) / max(np.linalg.norm(x), 1e-12))
                errs.append(rel)
                if rel < 1e-4:
                    exact_ok += 1
                pred_supp = set(int(i) for i in np.argpartition(np.abs(x_hat), -k_sp)[-k_sp:])
                inter = len(pred_supp & true_supp)
                f1s.append((2.0 * inter) / (2.0 * k_sp))
            res_k[name] = {
                "mean_rel_l2_error": round(float(np.mean(errs)), 6),
                "median_rel_l2_error": round(float(np.median(errs)), 6),
                "exact_recovery_rate": round(exact_ok / float(trials), 4),
                "mean_support_f1": round(float(np.mean(f1s)), 4),
            }
        sweep[f"k_{k_sp}"] = res_k

    return {
        "params": {"m": m, "n": n, "d_deg": d_deg, "trials": trials, "seed": seed},
        "expander_spec": spec.__dict__,
        "rip2_estimates": {
            "expander_cs": estimate_rip2_constant(Phi_exp, k_sparse=5, n_trials=250, seed=seed + 20),
            "random_sparse_d6": estimate_rip2_constant(Phi_rsp, k_sparse=5, n_trials=250, seed=seed + 21),
            "dense_gaussian": estimate_rip2_constant(Phi_gau, k_sparse=5, n_trials=250, seed=seed + 22),
        },
        "sparsity_sweep": sweep,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(benchmark_expander_vs_baselines(trials=20), indent=2))
