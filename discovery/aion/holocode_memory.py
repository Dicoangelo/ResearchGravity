#!/usr/bin/env python3
"""HoloCode: Homological Ultrametric Quasicrystal Context Code.

Encodes k logical agent invariants (both discrete symbolic constraints in F_2^k
and continuous semantic embeddings in R^{k x m}) non-locally into n physical
context slots via:
  1. A 2-complex C_2 --d2--> C_1 --d1--> C_0 (Tillich-Zemor hypergraph product)
     satisfying d1 @ d2 = 0 over F_2 (discrete) and R (continuous harmonic).
  2. An aperiodic golden-ratio Fibonacci / Sturmian quasicrystal interleaver
     breaking all periodic sliding-window and contiguous-burst resonances.
  3. A Parisi ultrametric priority tree assigning strictly nested distance
     protection tiers (T_0 core > T_1 mid > T_2 leaf) for graceful degradation
     above the compaction fault-tolerance threshold p_th.

Also includes exact homological erasure decoding (recovering the H_1 homology
class even when trivial 2-cell boundary gauge degrees of freedom are erased),
fast Tanner-graph peeling decoding, and baseline codecs (uncoded local, 3x
repetition, periodic homological without quasicrystal interleaving).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np

PHI = (1.0 + math.sqrt(5.0)) / 2.0
PHI_INV = 1.0 / PHI  # (sqrt(5) - 1) / 2


# ---------------------------------------------------------------------------
# GF(2) Linear Algebra (exact uint8 arithmetic)
# ---------------------------------------------------------------------------


def gf2_rref(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute reduced row echelon form over GF(2) and pivot column list."""
    mat = (np.asarray(matrix, dtype=np.uint8) & 1).copy()
    if mat.size == 0:
        return mat, []
    rows, cols = mat.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        ones = np.flatnonzero(mat[r:, c])
        if ones.size == 0:
            continue
        piv = r + int(ones[0])
        if piv != r:
            mat[[r, piv]] = mat[[piv, r]]
        col_mask = mat[:, c].astype(bool)
        col_mask[r] = False
        if np.any(col_mask):
            mat[col_mask] ^= mat[r]
        pivots.append(c)
        r += 1
    return mat, pivots


def gf2_rank(matrix: np.ndarray) -> int:
    """Exact rank over GF(2)."""
    if matrix.size == 0:
        return 0
    _, pivots = gf2_rref(matrix)
    return len(pivots)


def gf2_rowspace(matrix: np.ndarray) -> np.ndarray:
    """Basis rows for the row space of matrix over GF(2)."""
    if matrix.size == 0:
        return np.zeros((0, matrix.shape[1]), dtype=np.uint8)
    rref, pivots = gf2_rref(matrix)
    if not pivots:
        return np.zeros((0, matrix.shape[1]), dtype=np.uint8)
    return rref[: len(pivots)].copy()


def gf2_nullspace(matrix: np.ndarray) -> np.ndarray:
    """Return basis matrix K (rows) such that matrix @ K.T == 0 (mod 2)."""
    cols = matrix.shape[1]
    if matrix.shape[0] == 0:
        return np.eye(cols, dtype=np.uint8)
    rref, pivots = gf2_rref(matrix)
    piv_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in piv_set]
    if not free_cols:
        return np.zeros((0, cols), dtype=np.uint8)
    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for i, fc in enumerate(free_cols):
        basis[i, fc] = 1
        for row_idx, pc in enumerate(pivots):
            if rref[row_idx, fc]:
                basis[i, pc] = 1
    return basis


def gf2_solve(A: np.ndarray, B: np.ndarray) -> tuple[bool, np.ndarray | None]:
    """Solve A @ X == B (mod 2). Returns (solvable, one_solution_X)."""
    A = np.asarray(A, dtype=np.uint8) & 1
    B = np.asarray(B, dtype=np.uint8) & 1
    _, n = A.shape
    rhs_cols = B.shape[1]
    aug = np.hstack([A, B])
    rref, pivots = gf2_rref(aug)
    if any(p >= n for p in pivots):
        return False, None
    X = np.zeros((n, rhs_cols), dtype=np.uint8)
    for row_idx, pc in enumerate(pivots):
        X[pc] = rref[row_idx, n:]
    return True, X


# ---------------------------------------------------------------------------
# Seed Parity-Check Matrices
# ---------------------------------------------------------------------------


def cyclic_bidiagonal_matrix(length: int, signed: bool = False) -> np.ndarray:
    """L x L cyclic bidiagonal matrix (1-cycle parity check on C_L).

    Over GF(2): H[i,i]=1, H[i,(i+1)%L]=1, rank = L-1, k = 1, d = L.
    Over R (signed=True): H[i,i]=1, H[i,(i+1)%L]=-1, rank = L-1 for all L >= 2.
    """
    dtype = np.int64 if signed else np.uint8
    H = np.zeros((length, length), dtype=dtype)
    for i in range(length):
        H[i, i] = 1
        H[i, (i + 1) % length] = -1 if signed else 1
    return H


def hamming_7_4_3_matrix() -> np.ndarray:
    """Standard [7, 4, 3] Hamming parity-check matrix (3 x 7, full rank 3)."""
    return np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )


def extended_hamming_8_4_4_matrix() -> np.ndarray:
    """Extended [8, 4, 4] Hamming parity-check matrix (4 x 8, full rank 4)."""
    return np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 0, 1, 0, 1, 0, 1],
            [0, 0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )


def repetition_parity_matrix(length: int) -> np.ndarray:
    """(L-1) x L parity check matrix of [L, 1, L] repetition code."""
    H = np.zeros((length - 1, length), dtype=np.uint8)
    for i in range(length - 1):
        H[i, i] = 1
        H[i, i + 1] = 1
    return H


# ---------------------------------------------------------------------------
# Aperiodic Fibonacci / Quasicrystal Interleaver
# ---------------------------------------------------------------------------


def fibonacci_interleaver(n: int, alpha: float = PHI_INV) -> np.ndarray:
    """Return bijection perm[physical_slot] = logical_index via Sturmian golden sequence.

    Ranks logical indices j in {0..n-1} by fractional phase {j * alpha mod 1}.
    Because phi^-1 is maximally badly approximable (Hurwitz theorem), every
    contiguous physical window is a low-discrepancy cut-and-project sample of
    logical chain indices with zero periodic resonances.
    """
    if n <= 0:
        return np.zeros((0,), dtype=np.int64)
    j = np.arange(n, dtype=np.float64)
    phases = np.mod(j * alpha, 1.0)
    return np.argsort(phases, kind="mergesort").astype(np.int64)


def invert_perm(perm: np.ndarray) -> np.ndarray:
    """Return inverse permutation inv such that inv[perm[i]] == i."""
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


def periodic_interleaver(n: int) -> np.ndarray:
    """Identity (natural row-major periodic) ordering."""
    return np.arange(n, dtype=np.int64)


def burst_spread_metric(perm: np.ndarray, support_indices: list[int], burst_len: int) -> int:
    """Maximum number of entries of support_indices hit by any cyclic contiguous burst."""
    n = len(perm)
    inv = invert_perm(perm)
    phys = np.zeros(n, dtype=np.int64)
    for idx in support_indices:
        phys[inv[idx]] = 1
    ext = np.concatenate([phys, phys[: max(0, burst_len - 1)]])
    csum = np.concatenate([[0], np.cumsum(ext)])
    return int(np.max(csum[burst_len:] - csum[:n]))


# ---------------------------------------------------------------------------
# Discrete GF(2) Homological Chain Complex (Tillich-Zemor HGP)
# ---------------------------------------------------------------------------



def _validate_erased_indices(erased_phys: np.ndarray, n: int) -> np.ndarray:
    """Validate, bounds-check (0 <= e < n), and deduplicate physical erasure indices."""
    arr = np.asarray(erased_phys)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"erased_phys must be 1-D, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr)):
            raise ValueError("erased_phys must contain finite integer slot indices")
    elif not (np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_):
        raise ValueError(f"Unsupported erased_phys dtype: {arr.dtype}")
    if arr.dtype == np.bool_:
        if arr.size != n:
            raise ValueError(f"Boolean erasure mask length {arr.size} != n={n}")
        return np.flatnonzero(arr).astype(np.int64)
    idx = arr.astype(np.int64)
    if np.any(idx < 0) or np.any(idx >= n):
        raise ValueError(f"erased_phys contains out-of-range index outside [0, {n - 1}]")
    return np.unique(idx)


def _validate_binary_codeword(codeword_phys: np.ndarray, n: int) -> np.ndarray:
    """Validate binary codeword shape and values in {0, 1}."""
    arr = np.asarray(codeword_phys)
    if arr.shape != (n,):
        raise ValueError(f"codeword_phys must have shape ({n},), got {arr.shape}")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError("codeword_phys entries must be binary (0 or 1)")
    return arr.astype(np.uint8)


@dataclass
class HoloCodeComplex:
    """Discrete GF(2) homological context code built via HGP C_2 -> C_1 -> C_0.

    Physical slots: n = n1 * n2 + r1 * r2.
    Logical invariants: k = dim H_1 = dim ker(d1) - dim im(d2).
    """

    name: str
    d1: np.ndarray
    d2: np.ndarray
    n: int
    k: int
    ker_d1_dim: int
    im_d2_dim: int
    boundary_basis: np.ndarray
    logical_cycles: np.ndarray
    logical_cocycles: np.ndarray
    perm: np.ndarray
    inv_perm: np.ndarray
    d1_phys: np.ndarray
    lco_phys: np.ndarray
    logical_phys: np.ndarray
    boundary_phys: np.ndarray

    def verify_complex(self) -> dict[str, Any]:
        """Verify d1 @ d2 == 0, homology dimension, and biorthogonality."""
        prod = (self.d1.astype(np.int64) @ self.d2.astype(np.int64)) % 2
        d1_l = (self.d1.astype(np.int64) @ self.logical_cycles.T.astype(np.int64)) % 2
        lco_d2 = (self.logical_cocycles.astype(np.int64) @ self.d2.astype(np.int64)) % 2
        biorth = (
            self.logical_cocycles.astype(np.int64) @ self.logical_cycles.T.astype(np.int64)
        ) % 2
        return {
            "d1_d2_is_zero": bool(not np.any(prod)),
            "k_matches_homology": bool(self.k == self.ker_d1_dim - self.im_d2_dim),
            "logical_in_ker_d1": bool(not np.any(d1_l)),
            "cocycles_in_ker_d2T": bool(not np.any(lco_d2)),
            "biorthogonal_identity": bool(np.array_equal(biorth, np.eye(self.k, dtype=np.int64))),
        }

    def encode(self, message_bits: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        """Encode k logical bits into n physical context slots (optional gauge boundary)."""
        u = (np.asarray(message_bits, dtype=np.uint8) & 1).reshape(self.k)
        x = (u @ self.logical_phys) & 1
        if rng is not None and self.im_d2_dim > 0:
            w = rng.integers(0, 2, size=self.im_d2_dim, dtype=np.uint8)
            x = x ^ ((w @ self.boundary_phys) & 1)
        return x

    def is_erasure_recoverable(self, erased_phys: np.ndarray) -> bool:
        """Exact homology recovery criterion:

        The homology class [x] in H_1 = ker(d1)/im(d2) is 100% uniquely
        recoverable from surviving slots S iff NO vector z in ker(d1_phys[:, E])
        has nonzero cocycle projection lco_phys[:, E] @ z != 0.
        """
        erased = _validate_erased_indices(erased_phys, self.n)
        if erased.size == 0:
            return True
        if erased.size == self.n:
            return False
        d1_E = self.d1_phys[:, erased]
        ker_E = gf2_nullspace(d1_E)
        if ker_E.shape[0] == 0:
            return True
        lco_E = self.lco_phys[:, erased]
        proj = (ker_E.astype(np.int64) @ lco_E.T.astype(np.int64)) % 2
        return not bool(np.any(proj))

    def fast_check_recoverable(self, erased_phys: np.ndarray) -> bool:
        """Fast equivalent rank test for is_erasure_recoverable (identical mathematics!).

        ker(d1_E) subset ker(lco_E)  <==>  rank([d1_E; lco_E]) == rank(d1_E).
        """
        erased = _validate_erased_indices(erased_phys, self.n)
        if erased.size == 0:
            return True
        if erased.size == self.n:
            return False
        d1_E = self.d1_phys[:, erased]
        r_d1 = gf2_rank(d1_E)
        if r_d1 == erased.size:
            return True
        stacked = np.vstack([d1_E, self.lco_phys[:, erased]])
        return gf2_rank(stacked) == r_d1

    def decode(
        self, codeword_phys: np.ndarray, erased_phys: np.ndarray
    ) -> tuple[bool, np.ndarray | None]:
        """Exact syndrome + Gaussian-elimination homological erasure decoder."""
        erased = _validate_erased_indices(erased_phys, self.n)
        cw = np.asarray(codeword_phys)
        if cw.shape != (self.n,):
            raise ValueError(f"codeword_phys must have shape ({self.n},), got {cw.shape}")
        mask = np.ones(self.n, dtype=bool)
        if erased.size > 0:
            mask[erased] = False
        surv = np.flatnonzero(mask)
        if surv.size > 0 and not np.all((cw[surv] == 0) | (cw[surv] == 1)):
            raise ValueError("Surviving codeword_phys entries must be binary (0 or 1)")
        cw_u8 = np.zeros(self.n, dtype=np.uint8)
        if surv.size > 0:
            cw_u8[surv] = cw[surv].astype(np.uint8)
        if erased.size == 0:
            syndrome = (self.d1_phys @ cw_u8) & 1
            if np.any(syndrome):
                return False, None
            return True, (self.lco_phys @ cw_u8) & 1
        if not self.fast_check_recoverable(erased):
            return False, None
        rhs = (self.d1_phys[:, surv] @ cw_u8[surv]) & 1
        ok, x_E = gf2_solve(self.d1_phys[:, erased], rhs[:, None])
        if not ok or x_E is None:
            return False, None
        recon = cw_u8.copy()
        recon[erased] = x_E[:, 0]
        # Defensive parity verification on reconstructed codeword
        if np.any((self.d1_phys @ recon) & 1):
            return False, None
        return True, (self.lco_phys @ recon) & 1

    def decode_peeling(
        self, codeword_phys: np.ndarray, erased_phys: np.ndarray
    ) -> tuple[bool, np.ndarray | None]:
        """Linear-time Tanner-graph peeling decoder with homology-gauge completion."""
        erased = _validate_erased_indices(erased_phys, self.n)
        cw = np.asarray(codeword_phys)
        if cw.shape != (self.n,):
            raise ValueError(f"codeword_phys must have shape ({self.n},), got {cw.shape}")
        mask = np.ones(self.n, dtype=bool)
        if erased.size > 0:
            mask[erased] = False
        surv = np.flatnonzero(mask)
        if surv.size > 0 and not np.all((cw[surv] == 0) | (cw[surv] == 1)):
            raise ValueError("Surviving codeword_phys entries must be binary (0 or 1)")
        vals = np.zeros(self.n, dtype=np.uint8)
        if surv.size > 0:
            vals[surv] = cw[surv].astype(np.uint8)
        erased_set = set(int(i) for i in erased)
        if not erased_set:
            if np.any((self.d1_phys @ vals) & 1):
                return False, None
            return True, (self.lco_phys @ vals) & 1
        H = self.d1_phys
        m = H.shape[0]
        row_erased: list[set[int]] = []
        col_rows: dict[int, list[int]] = {e: [] for e in erased_set}
        queue: list[int] = []
        for r in range(m):
            cols = np.flatnonzero(H[r])
            e_cols = {int(c) for c in cols if int(c) in erased_set}
            row_erased.append(e_cols)
            for c in e_cols:
                col_rows[c].append(r)
            if len(e_cols) == 1:
                queue.append(r)
        while queue:
            r = queue.pop()
            if len(row_erased[r]) != 1:
                continue
            target = next(iter(row_erased[r]))
            if target not in erased_set:
                continue
            known_cols = [int(c) for c in np.flatnonzero(H[r]) if int(c) != target]
            vals[target] = int(np.sum(vals[known_cols]) & 1) if known_cols else 0
            erased_set.remove(target)
            for rr in col_rows[target]:
                if target in row_erased[rr]:
                    row_erased[rr].remove(target)
                    if len(row_erased[rr]) == 1:
                        queue.append(rr)
        if not erased_set:
            if np.any((self.d1_phys @ vals) & 1):
                return False, None
            return True, (self.lco_phys @ vals) & 1
        rem = np.array(sorted(erased_set), dtype=np.int64)
        if self.fast_check_recoverable(rem):
            return self.decode(vals, rem)
        return False, None

    def recoverable_logical_count(self, erased_phys: np.ndarray) -> int:
        """Exact count of logical coordinates i in {0..k-1} uniquely determined under E.

        Logical coordinate i is uniquely determined iff row i of lco_phys[:, E]
        lies in rowspace(d1_phys[:, E]).
        """
        erased = _validate_erased_indices(erased_phys, self.n)
        if erased.size == 0:
            return self.k
        if erased.size == self.n:
            return 0
        d1_E = self.d1_phys[:, erased]
        r_base = gf2_rank(d1_E)
        if r_base == erased.size:
            return self.k
        lco_E = self.lco_phys[:, erased]
        base = gf2_rowspace(d1_E)
        ok_count = 0
        for i in range(self.k):
            if gf2_rank(np.vstack([base, lco_E[i : i + 1]])) == r_base:
                ok_count += 1
        return ok_count

    def min_homological_distance_exact(self, max_weight: int = 4) -> int | None:
        """Exhaustively find minimum weight of non-trivial 1-cycle up to max_weight."""
        for w in range(1, min(max_weight, self.n) + 1):
            for idxs in combinations(range(self.n), w):
                if not self.fast_check_recoverable(np.array(idxs, dtype=np.int64)):
                    return w
        return None


def build_hgp_complex(
    H1: np.ndarray,
    H2: np.ndarray,
    name: str = "hgp",
    interleaver: str = "fibonacci",
) -> HoloCodeComplex:
    """Construct Tillich-Zemor Hypergraph Product complex C_2 -> C_1 -> C_0 over GF(2)."""
    A = np.asarray(H1, dtype=np.uint8) & 1
    B = np.asarray(H2, dtype=np.uint8) & 1
    r1, n1 = A.shape
    r2, n2 = B.shape

    d1 = np.hstack([np.kron(A, np.eye(n2, dtype=np.uint8)), np.kron(np.eye(r1, dtype=np.uint8), B.T)])
    d2 = np.vstack([np.kron(np.eye(n1, dtype=np.uint8), B.T), np.kron(A, np.eye(r2, dtype=np.uint8))])
    d1 &= 1
    d2 &= 1
    n = d1.shape[1]

    assert not np.any((d1.astype(np.int64) @ d2.astype(np.int64)) % 2), "d1 @ d2 != 0"

    ker_d1 = gf2_nullspace(d1)
    boundary_basis = gf2_rowspace(d2.T)
    ker_dim = ker_d1.shape[0]
    im_dim = boundary_basis.shape[0]
    k = ker_dim - im_dim

    current = boundary_basis.copy()
    cur_rank = im_dim
    logical_rows: list[np.ndarray] = []
    for row in ker_d1:
        cand = np.vstack([current, row[None, :]]) if current.shape[0] > 0 else row[None, :]
        new_rank = gf2_rank(cand)
        if new_rank > cur_rank:
            logical_rows.append(row.copy())
            current = cand
            cur_rank = new_rank
            if len(logical_rows) == k:
                break
    assert len(logical_rows) == k, f"Expected {k} logical rows, got {len(logical_rows)}"
    logical_cycles = np.vstack(logical_rows) if k > 0 else np.zeros((0, n), dtype=np.uint8)

    M = np.vstack([boundary_basis, logical_cycles]) if im_dim > 0 else logical_cycles
    rhs = np.vstack([np.zeros((im_dim, k), dtype=np.uint8), np.eye(k, dtype=np.uint8)])
    ok, X = gf2_solve(M, rhs)
    assert ok and X is not None, "Failed to solve biorthogonal cocycle basis"
    logical_cocycles = X.T.copy()

    if interleaver == "fibonacci":
        perm = fibonacci_interleaver(n)
    elif interleaver == "periodic":
        perm = periodic_interleaver(n)
    else:
        raise ValueError(f"Unknown interleaver: {interleaver}")
    inv_perm = invert_perm(perm)

    return HoloCodeComplex(
        name=name,
        d1=d1,
        d2=d2,
        n=n,
        k=k,
        ker_d1_dim=ker_dim,
        im_d2_dim=im_dim,
        boundary_basis=boundary_basis,
        logical_cycles=logical_cycles,
        logical_cocycles=logical_cocycles,
        perm=perm,
        inv_perm=inv_perm,
        d1_phys=d1[:, perm],
        lco_phys=logical_cocycles[:, perm],
        logical_phys=logical_cycles[:, perm],
        boundary_phys=boundary_basis[:, perm],
    )


def build_toric_holocode(L: int, interleaver: str = "fibonacci") -> HoloCodeComplex:
    """Build L x L toric code complex (n = 2*L^2, k = 2, d_hom = L, p_th = 0.50)."""
    C = cyclic_bidiagonal_matrix(L, signed=False)
    return build_hgp_complex(C, C, name=f"toric_L{L}_{interleaver}", interleaver=interleaver)


# ---------------------------------------------------------------------------
# Parisi Ultrametric 3-Tier Nested HoloCode
# ---------------------------------------------------------------------------


@dataclass
class UltrametricTier:
    tier_id: int
    label: str
    code: HoloCodeComplex
    global_slots: np.ndarray


class ParisiUltrametricHoloCode:
    """3-tier Parisi ultrametric nested homological code under global Fibonacci map.

    Tiers (strictly decreasing homological distance and resilience threshold):
      - Tier 0 (core identity):   Toric L=5 (n=50, k=2, d=5, asymptotic p_th=0.50)
      - Tier 1 (constraints):     HGP Hamming [7,4,3] x [7,4,3] (n=58, k=16, d=3)
      - Tier 2 (leaf details):    HGP Parity [4,3,2] x [4,3,2] (n=17, k=9, d=2)
    Total physical budget n = 125 slots, k = 27 logical invariants.

    Ultrametric tree metric d_UM(i, j):
      - 0.00 if i == j
      - 0.25 if same tier
      - 0.50 between T1 and T2
      - 1.00 between T0 and {T1, T2}
    Satisfies the strong triangle inequality d(x, z) <= max(d(x, y), d(y, z)).
    """

    def __init__(self, interleaver: str = "fibonacci") -> None:
        t0 = build_toric_holocode(5, interleaver="periodic")
        H7 = hamming_7_4_3_matrix()
        t1 = build_hgp_complex(H7, H7, name="hgp_hamming_mid", interleaver="periodic")
        P4 = np.array([[1, 1, 1, 1]], dtype=np.uint8)
        t2 = build_hgp_complex(P4, P4, name="hgp_parity_leaf", interleaver="periodic")

        self.codes = [t0, t1, t2]
        self.total_n = sum(c.n for c in self.codes)
        self.total_k = sum(c.k for c in self.codes)
        self.interleaver = interleaver
        self.global_perm = (
            fibonacci_interleaver(self.total_n)
            if interleaver == "fibonacci"
            else periodic_interleaver(self.total_n)
        )
        self.inv_global_perm = invert_perm(self.global_perm)

        self.tiers: list[UltrametricTier] = []
        offset = 0
        labels = ["T0_core_identity", "T1_constraints", "T2_leaf_details"]
        for tid, code in enumerate(self.codes):
            local_range = np.arange(offset, offset + code.n, dtype=np.int64)
            global_slots = self.inv_global_perm[local_range]
            self.tiers.append(UltrametricTier(tid, labels[tid], code, global_slots))
            offset += code.n

        self.invariant_tier: list[int] = []
        for t in self.tiers:
            self.invariant_tier.extend([t.tier_id] * t.code.k)

    def ultrametric_distance(self, inv_i: int, inv_j: int) -> float:
        if inv_i == inv_j:
            return 0.0
        ti, tj = self.invariant_tier[inv_i], self.invariant_tier[inv_j]
        if ti == tj:
            return 0.25
        if (ti == 0) != (tj == 0):
            return 1.0
        return 0.5

    def verify_ultrametric_inequality(self) -> bool:
        n_inv = self.total_k
        for x in range(n_inv):
            for y in range(n_inv):
                dxy = self.ultrametric_distance(x, y)
                for z in range(n_inv):
                    if self.ultrametric_distance(x, z) > max(dxy, self.ultrametric_distance(y, z)) + 1e-12:
                        return False
        return True

    def tier_survival(self, erased_global: np.ndarray) -> dict[int, bool]:
        erased_set = set(int(e) for e in erased_global)
        out: dict[int, bool] = {}
        for tier in self.tiers:
            local_erased = [
                loc for loc, gpos in enumerate(tier.global_slots) if int(gpos) in erased_set
            ]
            out[tier.tier_id] = tier.code.fast_check_recoverable(
                np.array(local_erased, dtype=np.int64)
            )
        return out

    def tier_invariant_fractions(self, erased_global: np.ndarray) -> dict[int, float]:
        erased_set = set(int(e) for e in erased_global)
        out: dict[int, float] = {}
        for tier in self.tiers:
            local_erased = np.array(
                [loc for loc, gpos in enumerate(tier.global_slots) if int(gpos) in erased_set],
                dtype=np.int64,
            )
            out[tier.tier_id] = tier.code.recoverable_logical_count(local_erased) / float(tier.code.k)
        return out


# ---------------------------------------------------------------------------
# Continuous Real-Valued Homological Harmonic Frame Code (R^{k x m})
# ---------------------------------------------------------------------------


class ContinuousHoloCode:
    """Continuous Parseval tight-frame homological code on real embeddings R^{k x m}.

    Builds the discrete Hodge 1-Laplacian Delta_1 = d1^T d1 + d2 d2^T on a
    real HGP chain complex satisfying d1 @ d2 = 0 identically over R.
    Its harmonic nullspace H^1 = ker(Delta_1) = ker(d1) cap ker(d2^T) yields an
    orthonormal Parseval frame Q in R^{n x k} (Q^T Q = I_k).

    Encoding k semantic embedding vectors U in R^{k x m}:
        X_phys = Q_phys @ U  (interleaved by Fibonacci golden-ratio map).
    Decoding from surviving slots S:
        U_hat = argmin_V ||Q_S V - X_S||_F^2 = pinv(Q_S) @ X_S.
    """

    def __init__(
        self,
        H1_real: np.ndarray,
        H2_real: np.ndarray,
        interleaver: str = "fibonacci",
        name: str = "continuous_hgp",
    ) -> None:
        A = np.asarray(H1_real, dtype=np.float64)
        B = np.asarray(H2_real, dtype=np.float64)
        r1, n1 = A.shape
        r2, n2 = B.shape
        self.name = name

        self.d1 = np.hstack([np.kron(A, np.eye(n2)), np.kron(np.eye(r1), B.T)])
        self.d2 = np.vstack([np.kron(np.eye(n1), B.T), -np.kron(A, np.eye(r2))])
        self.chain_residual = float(np.max(np.abs(self.d1 @ self.d2)))
        assert self.chain_residual < 1e-12, f"Real chain complex failed: {self.chain_residual}"

        self.n = self.d1.shape[1]
        self.laplacian_1 = self.d1.T @ self.d1 + self.d2 @ self.d2.T
        eigvals, eigvecs = np.linalg.eigh(self.laplacian_1)
        tol = 1e-9 * max(1.0, float(np.max(eigvals)))
        harm_mask = eigvals <= tol
        self.Q = eigvecs[:, harm_mask].copy()
        self.k = self.Q.shape[1]

        if interleaver == "fibonacci":
            self.perm = fibonacci_interleaver(self.n)
        elif interleaver == "periodic":
            self.perm = periodic_interleaver(self.n)
        else:
            raise ValueError(f"Unknown interleaver: {interleaver}")
        self.inv_perm = invert_perm(self.perm)
        self.Q_phys = self.Q[self.perm, :]

    def verify(self) -> dict[str, Any]:
        return {
            "d1_d2_max_abs": self.chain_residual,
            "n": self.n,
            "k": self.k,
            "rate": round(self.k / self.n, 6),
            "parseval_orth_err": float(np.max(np.abs(self.Q.T @ self.Q - np.eye(self.k)))),
            "d1_Q_max_abs": float(np.max(np.abs(self.d1 @ self.Q))),
            "d2T_Q_max_abs": float(np.max(np.abs(self.d2.T @ self.Q))),
        }

    def encode(self, U: np.ndarray) -> np.ndarray:
        U_arr = np.asarray(U, dtype=np.float64)
        if U_arr.ndim != 2 or U_arr.shape[0] != self.k:
            raise ValueError(f"U must have shape ({self.k}, m), got {U_arr.shape}")
        if not np.all(np.isfinite(U_arr)):
            raise ValueError("U contains NaN or Inf values")
        return self.Q_phys @ U_arr

    def decode(
        self, X_phys: np.ndarray, erased_phys: np.ndarray, rcond: float = 1e-8
    ) -> tuple[np.ndarray, int, float]:
        X_arr = np.asarray(X_phys, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] != self.n:
            raise ValueError(f"X_phys must have shape ({self.n}, m), got {X_arr.shape}")
        erased = _validate_erased_indices(erased_phys, self.n)
        mask = np.ones(self.n, dtype=bool)
        if erased.size > 0:
            mask[erased] = False
        surv = np.flatnonzero(mask)
        if surv.size == 0:
            raise ValueError("All physical slots erased; zero surviving observations")
        Q_S = self.Q_phys[surv, :]
        X_S = X_arr[surv, :]
        if not np.all(np.isfinite(X_S)):
            raise ValueError("Surviving X_phys entries contain NaN or Inf values")
        svals = np.linalg.svd(Q_S, compute_uv=False)
        eff_rank = int(np.sum(svals > rcond * max(1.0, float(svals[0]) if svals.size else 1.0)))
        cond = (
            float(svals[0] / svals[-1])
            if (svals.size == self.k and svals[-1] > 1e-12)
            else float("inf")
        )
        U_hat, _, _, _ = np.linalg.lstsq(Q_S, X_S, rcond=rcond)
        return U_hat, eff_rank, cond


# ---------------------------------------------------------------------------
# Baseline Erasure Evaluators
# ---------------------------------------------------------------------------


def uncoded_all_survive(k: int, erased_phys: np.ndarray) -> bool:
    """Uncoded local slots place k invariants in physical slots 0..k-1 (d = 1)."""
    return not bool(np.any(erased_phys < k))


def uncoded_fraction_survive(k: int, erased_phys: np.ndarray) -> float:
    erased_set = {int(e) for e in erased_phys if e < k}
    return (k - len(erased_set)) / float(k)


def repetition_3x_all_survive(k: int, erased_phys: np.ndarray, striped: bool = False) -> bool:
    """3x repetition stores each invariant 3 times in 3k slots (R = 1/3, d = 3)."""
    n_rep = 3 * k
    erased_set = {int(e) for e in erased_phys if e < n_rep}
    for i in range(k):
        slots = (i, i + k, i + 2 * k) if striped else (3 * i, 3 * i + 1, 3 * i + 2)
        if all(s in erased_set for s in slots):
            return False
    return True


def repetition_3x_fraction_survive(k: int, erased_phys: np.ndarray, striped: bool = False) -> float:
    n_rep = 3 * k
    erased_set = {int(e) for e in erased_phys if e < n_rep}
    ok = 0
    for i in range(k):
        slots = (i, i + k, i + 2 * k) if striped else (3 * i, 3 * i + 1, 3 * i + 2)
        if not all(s in erased_set for s in slots):
            ok += 1
    return ok / float(k)


def self_test() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for L in (3, 5):
        tc = build_toric_holocode(L, interleaver="fibonacci")
        v = tc.verify_complex()
        assert all(v.values()), f"Toric L={L} failed: {v}"
        rng = np.random.default_rng(42 + L)
        msg = rng.integers(0, 2, size=tc.k, dtype=np.uint8)
        cw = tc.encode(msg, rng=rng)
        erased = rng.choice(tc.n, size=L - 1, replace=False)
        ok, dec = tc.decode(cw, erased)
        assert ok and dec is not None and np.array_equal(dec, msg)
        ok_p, dec_p = tc.decode_peeling(cw, erased)
        assert ok_p and dec_p is not None and np.array_equal(dec_p, msg)
        out[f"toric_L{L}"] = {"n": tc.n, "k": tc.k, "verify": v, "exact_and_peeling_ok": True}

    H7 = hamming_7_4_3_matrix()
    hgp = build_hgp_complex(H7, H7, name="hgp_7_4_3", interleaver="fibonacci")
    vh = hgp.verify_complex()
    assert all(vh.values()), f"HGP failed: {vh}"
    rng = np.random.default_rng(99)
    msg = rng.integers(0, 2, size=hgp.k, dtype=np.uint8)
    cw = hgp.encode(msg, rng=rng)
    erased = rng.choice(hgp.n, size=2, replace=False)
    ok, dec = hgp.decode(cw, erased)
    assert ok and dec is not None and np.array_equal(dec, msg)
    out["hgp_hamming"] = {"n": hgp.n, "k": hgp.k, "verify": vh, "exact_decode_ok": True}

    um = ParisiUltrametricHoloCode(interleaver="fibonacci")
    assert um.verify_ultrametric_inequality()
    out["ultrametric"] = {
        "total_n": um.total_n,
        "total_k": um.total_k,
        "strong_triangle_ok": True,
        "tiers": [{"id": t.tier_id, "label": t.label, "n": t.code.n, "k": t.code.k} for t in um.tiers],
    }

    ch = ContinuousHoloCode(H7.astype(np.float64), H7.astype(np.float64), interleaver="fibonacci")
    vc = ch.verify()
    U = rng.standard_normal((ch.k, 16))
    X = ch.encode(U)
    U_hat, rank, cond = ch.decode(X, np.arange(0, 29))  # 50% contiguous burst!
    max_err = float(np.max(np.abs(U_hat - U)))
    out["continuous_hgp"] = {**vc, "burst29_50pct_rank": rank, "burst29_cond": cond, "burst29_max_err": max_err}
    return out


if __name__ == "__main__":
    print(json.dumps(self_test(), indent=2))
