"""Part I: DiracGlass - Non-Abelian Clifford-Dirac Spin Glass & Chiral Ultrametricity.

Compares:
  1. Classical Ising SK Spin Glass (m=1, real symmetric -> AI / GOE)
  2. Vector Heisenberg Spin Glass (m=3, isotropic MC / SO(3) gauge links for RMT -> AI / GOE)
  3. DiracGlass Cl_3 Spin-Orbit/Gauge Glass (m=4 real / C^2 spinor, T^2=-I -> AII / GSE)
  4. DiracGlass Cl_4 Chiral Spin Glass (m=8 real / C^4 Dirac spinor, {gamma5, D}=0, T^2=-I, C^2=-I -> CII)
  5. DiracGlass Cl_4 Chiral Broken-T (Peierls U(1) flux, {gamma5, D}=0 -> AIII / GUE)

Includes:
  - Exact spectral diagonalization (N = 16, 24, 32, 48; 50 disorder realizations each)
    measuring <r>, Kramers doublet splitting, chiral pairing residual, Banks-Casher zero-mode
    density rho(0), smallest rescaled eigenvalue lambda_1 / Delta, and topological index test.
  - Non-Abelian plaquette holonomy distribution vs Abelian Z2 Ising.
  - Numba-accelerated Parallel Tempering + microcanonical overrelaxation Monte Carlo
    (N = 16, 24, 32, 48; 50 disorder realizations x 6 independent replicas each)
    measuring Edwards-Anderson link overlap, gauge-invariant spinor/chiral order parameters,
    and Katzgraber-Hartmann-Young Parisi ultrametricity violation index K_KHY vs shuffled null.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

try:
    from numba import njit
except ImportError:

    def njit(fn):  # type: ignore[misc]
        return fn

# Reference Atas et al. (2013) level-spacing ratio <r>
R_REF = {
    "Poisson": 0.3863,
    "GOE": 0.5307,
    "GUE": 0.5996,
    "GSE": 0.6744,
}


def _weyl_cl4_np() -> tuple[np.ndarray, np.ndarray]:
    i2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    z2 = np.zeros((2, 2), dtype=np.complex128)
    g1 = np.block([[z2, -1j * sx], [1j * sx, z2]])
    g2 = np.block([[z2, -1j * sy], [1j * sy, z2]])
    g3 = np.block([[z2, -1j * sz], [1j * sz, z2]])
    g4 = np.block([[z2, i2], [i2, z2]])
    g5 = g1 @ g2 @ g3 @ g4
    return np.stack([g1, g2, g3, g4], axis=0), g5


def _paulis_np() -> np.ndarray:
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    return np.stack([sx, sy, sz], axis=0)


def _mean_r_ratio(eigs: np.ndarray) -> np.ndarray:
    if len(eigs) < 3:
        return np.array([], dtype=np.float64)
    s = np.diff(eigs)
    # Guard against numerical zeros in degenerate spectra
    num = np.minimum(s[:-1], s[1:])
    den = np.maximum(s[:-1], s[1:])
    mask = den > 1e-12
    return num[mask] / den[mask]


def _bulk_slice(eigs: np.ndarray, chiral: bool = False, trim: float = 0.15) -> np.ndarray:
    vals = np.sort(np.real(eigs))
    if chiral:
        pos = vals[vals > 1e-10]
        if len(pos) < 6:
            return pos
        lo = int(len(pos) * trim)
        hi = len(pos) - int(len(pos) * trim)
        return pos[lo:hi]
    lo = int(len(vals) * trim)
    hi = len(vals) - int(len(vals) * trim)
    return vals[lo:hi]


def _collapse_kramers(eigs: np.ndarray) -> tuple[np.ndarray, float]:
    vals = np.sort(np.real(eigs))
    if len(vals) % 2 != 0:
        return vals, 0.0
    max_split = float(np.max(np.abs(vals[1::2] - vals[0::2])))
    return vals[::2], max_split


def _random_so3_batch(rng: np.random.Generator, count: int) -> np.ndarray:
    # Haar random SO(3) via QR with positive diagonal & det=+1
    m = rng.standard_normal((count, 3, 3))
    q, r = np.linalg.qr(m)
    d = np.sign(np.diagonal(r, axis1=-2, axis2=-1))
    d[d == 0] = 1.0
    q = q * d[:, None, :]
    dets = np.linalg.det(q)
    neg = dets < 0
    q[neg, :, 0] *= -1.0
    return q


def _gamma_to_real_o2d(gamma: np.ndarray) -> np.ndarray:
    # For Hermitian unitary gamma = A + iB, Re(psi_i^dag gamma psi_j) = x_i^T G x_j
    a = np.real(gamma)
    b = np.imag(gamma)
    return np.block([[a, -b], [b, a]])


def run_plaquette_holonomy_experiment(seed: int = 202601, n_plaq: int = 2000) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    gammas, _ = _weyl_cl4_np()
    paulis = _paulis_np()

    # Ising Z2: product of 4 random signs in {-1, +1}
    s = rng.choice([-1.0, 1.0], size=(n_plaq, 4))
    w_ising = np.prod(s, axis=1)

    # SO(3): product of 4 Haar SO(3) link matrices; normalized trace (Tr(W)-1)/2 = cos(theta)
    r_links = _random_so3_batch(rng, n_plaq * 4).reshape(n_plaq, 4, 3, 3)
    w_so3 = r_links[:, 0] @ r_links[:, 1] @ r_links[:, 2] @ r_links[:, 3]
    tr_so3 = (np.trace(w_so3, axis1=-2, axis2=-1) - 1.0) / 2.0
    comm_so3 = np.linalg.norm(
        w_so3[: n_plaq // 2] @ w_so3[n_plaq // 2 :] - w_so3[n_plaq // 2 :] @ w_so3[: n_plaq // 2],
        axis=(-2, -1),
    )

    # Cl_3: 4 random unit vectors u . sigma (Hermitian unitary elements)
    u = rng.standard_normal((n_plaq, 4, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    g3 = np.einsum("pka,aij->pkij", u, paulis)
    w_cl3 = g3[:, 0] @ g3[:, 1] @ g3[:, 2] @ g3[:, 3]
    tr_cl3 = np.real(np.trace(w_cl3, axis1=-2, axis2=-1)) / 2.0
    comm_cl3 = np.linalg.norm(
        w_cl3[: n_plaq // 2] @ w_cl3[n_plaq // 2 :] - w_cl3[n_plaq // 2 :] @ w_cl3[: n_plaq // 2],
        axis=(-2, -1),
    )

    # Cl_4: 4 random unit vectors a . gamma (Hermitian unitary Spin(4) generators)
    a = rng.standard_normal((n_plaq, 4, 4))
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    g4 = np.einsum("pka,aij->pkij", a, gammas)
    w_cl4 = g4[:, 0] @ g4[:, 1] @ g4[:, 2] @ g4[:, 3]
    tr_cl4 = np.real(np.trace(w_cl4, axis1=-2, axis2=-1)) / 4.0
    comm_cl4 = np.linalg.norm(
        w_cl4[: n_plaq // 2] @ w_cl4[n_plaq // 2 :] - w_cl4[n_plaq // 2 :] @ w_cl4[: n_plaq // 2],
        axis=(-2, -1),
    )

    def _stats(tr_vals: np.ndarray, comm_vals: np.ndarray | None, d_mat: int) -> dict[str, Any]:
        interior = float(np.mean(np.abs(tr_vals) < 0.99))
        return {
            "mean_norm_trace": round(float(np.mean(tr_vals)), 5),
            "std_norm_trace": round(float(np.std(tr_vals)), 5),
            "min_norm_trace": round(float(np.min(tr_vals)), 5),
            "max_norm_trace": round(float(np.max(tr_vals)), 5),
            "frac_strictly_interior": round(interior, 5),
            "mean_commutator_norm_normalized": (
                round(float(np.mean(comm_vals) / math.sqrt(d_mat)), 5) if comm_vals is not None else 0.0
            ),
            "frac_non_commuting": (
                round(float(np.mean(comm_vals > 1e-10)), 5) if comm_vals is not None else 0.0
            ),
        }

    return {
        "n_plaquettes": n_plaq,
        "ising_Z2": _stats(w_ising, None, 1),
        "heisenberg_SO3": _stats(tr_so3, comm_so3, 3),
        "dirac_Cl3": _stats(tr_cl3, comm_cl3, 2),
        "dirac_Cl4": _stats(tr_cl4, comm_cl4, 4),
    }


def run_spectral_experiment(
    sizes: list[int] | None = None,
    n_realizations: int = 50,
    seed: int = 202602,
) -> dict[str, Any]:
    if sizes is None:
        sizes = [16, 24, 32, 48]
    rng = np.random.default_rng(seed)
    gammas, g5_single = _weyl_cl4_np()
    paulis = _paulis_np()
    i2 = np.eye(2, dtype=np.complex128)

    results: dict[str, Any] = {}
    for N in sizes:
        iu, ju = np.triu_indices(N, k=1)
        nb = len(iu)
        scale_j = 1.0 / math.sqrt(N)
        g5_full = np.kron(np.eye(N, dtype=np.complex128), g5_single)

        model_data: dict[str, dict[str, list[float]]] = {
            m: {
                "r_vals": [],
                "r_means": [],
                "kramers_max_split": [],
                "chiral_pair_res": [],
                "rho0_ratio": [],
                "lam1_over_delta": [],
                "zero_modes": [],
            }
            for m in (
                "ising_sk",
                "heisenberg_so3",
                "dirac_cl3_symplectic",
                "dirac_cl4_chiral_cii",
                "dirac_cl4_chiral_aiii",
            )
        }

        for _ in range(n_realizations):
            J = rng.normal(0.0, scale_j, size=nb)

            # 1. Classical Ising SK (AI / GOE)
            H_is = np.zeros((N, N), dtype=np.float64)
            H_is[iu, ju] = J
            H_is[ju, iu] = J
            e_is = np.linalg.eigvalsh(H_is)
            b_is = _bulk_slice(e_is, chiral=False)
            rv = _mean_r_ratio(b_is)
            model_data["ising_sk"]["r_vals"].extend(rv.tolist())
            model_data["ising_sk"]["r_means"].append(float(np.mean(rv)))
            delta_is = float(np.mean(np.diff(b_is)))
            model_data["ising_sk"]["rho0_ratio"].append(
                float(np.sum(np.abs(e_is) < 0.5 * delta_is))
            )
            model_data["ising_sk"]["lam1_over_delta"].append(
                float(np.min(np.abs(e_is)) / delta_is)
            )

            # 2. Vector Heisenberg SO(3) gauge glass (AI / GOE)
            R = _random_so3_batch(rng, nb)
            H_he = np.zeros((N, N, 3, 3), dtype=np.float64)
            H_he[iu, ju] = J[:, None, None] * R
            H_he[ju, iu] = J[:, None, None] * np.swapaxes(R, -1, -2)
            H_he = H_he.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N)
            e_he = np.linalg.eigvalsh(H_he)
            b_he = _bulk_slice(e_he, chiral=False)
            rv = _mean_r_ratio(b_he)
            model_data["heisenberg_so3"]["r_vals"].extend(rv.tolist())
            model_data["heisenberg_so3"]["r_means"].append(float(np.mean(rv)))
            delta_he = float(np.mean(np.diff(b_he)))
            model_data["heisenberg_so3"]["rho0_ratio"].append(
                float(np.sum(np.abs(e_he) < 0.5 * delta_he))
            )
            model_data["heisenberg_so3"]["lam1_over_delta"].append(
                float(np.min(np.abs(e_he)) / delta_he)
            )

            # 3. DiracGlass Cl_3 spin-orbit/gauge glass (AII / GSE, T^2 = -I)
            q_vec = rng.standard_normal((nb, 4))
            q_vec /= np.linalg.norm(q_vec, axis=-1, keepdims=True)
            c0 = q_vec[:, 0]
            u = q_vec[:, 1:]
            # Upper triangle: J * (c0 I + i u . sigma); lower triangle: J * (c0 I - i u . sigma) = upper^dag
            blocks_up = J[:, None, None] * (
                c0[:, None, None] * i2[None, :, :]
                + 1j * np.einsum("ba,aij->bij", u, paulis)
            )
            H_c3 = np.zeros((N, N, 2, 2), dtype=np.complex128)
            H_c3[iu, ju] = blocks_up
            H_c3[ju, iu] = np.conj(np.swapaxes(blocks_up, -1, -2))
            H_c3 = H_c3.transpose(0, 2, 1, 3).reshape(2 * N, 2 * N)
            e_c3 = np.linalg.eigvalsh(H_c3)
            e_c3_red, k_split = _collapse_kramers(e_c3)
            b_c3 = _bulk_slice(e_c3_red, chiral=False)
            rv = _mean_r_ratio(b_c3)
            model_data["dirac_cl3_symplectic"]["r_vals"].extend(rv.tolist())
            model_data["dirac_cl3_symplectic"]["r_means"].append(float(np.mean(rv)))
            model_data["dirac_cl3_symplectic"]["kramers_max_split"].append(k_split)
            delta_c3 = float(np.mean(np.diff(b_c3)))
            model_data["dirac_cl3_symplectic"]["rho0_ratio"].append(
                float(np.sum(np.abs(e_c3_red) < 0.5 * delta_c3))
            )
            model_data["dirac_cl3_symplectic"]["lam1_over_delta"].append(
                float(np.min(np.abs(e_c3_red)) / delta_c3)
            )

            # 4. DiracGlass Cl_4 Chiral Spin Glass (CII, {g5, D}=0, T^2=-I, C^2=-I)
            a4 = rng.standard_normal((nb, 4))
            a4 /= np.linalg.norm(a4, axis=-1, keepdims=True)
            b_c4 = J[:, None, None] * np.einsum("ba,aij->bij", a4, gammas)
            D_c4 = np.zeros((N, N, 4, 4), dtype=np.complex128)
            D_c4[iu, ju] = b_c4
            D_c4[ju, iu] = b_c4  # symmetric bond vector, gammas are Hermitian => D^dag = D
            D_c4 = D_c4.transpose(0, 2, 1, 3).reshape(4 * N, 4 * N)
            if _ == 0 and N == sizes[0]:
                # Exact sanity check of chiral anticommutator on first realization
                anti_norm = float(np.max(np.abs(g5_full @ D_c4 + D_c4 @ g5_full)))
                if anti_norm > 1e-12:
                    raise AssertionError(f"Cl4 chiral symmetry broken: {anti_norm}")
            e_c4 = np.linalg.eigvalsh(D_c4)
            pair_res = float(np.max(np.abs(e_c4 + e_c4[::-1])))
            e_c4_red, k_split4 = _collapse_kramers(e_c4)
            pos_c4 = np.sort(e_c4_red[e_c4_red > 1e-10])
            b_pos4 = _bulk_slice(e_c4_red, chiral=True)
            rv = _mean_r_ratio(b_pos4)
            model_data["dirac_cl4_chiral_cii"]["r_vals"].extend(rv.tolist())
            model_data["dirac_cl4_chiral_cii"]["r_means"].append(float(np.mean(rv)))
            model_data["dirac_cl4_chiral_cii"]["kramers_max_split"].append(k_split4)
            model_data["dirac_cl4_chiral_cii"]["chiral_pair_res"].append(pair_res)
            delta_c4 = float(np.mean(np.diff(b_pos4)))
            model_data["dirac_cl4_chiral_cii"]["rho0_ratio"].append(
                float(np.sum(np.abs(e_c4_red) < 0.5 * delta_c4))
            )
            model_data["dirac_cl4_chiral_cii"]["lam1_over_delta"].append(
                float(pos_c4[0] / delta_c4)
            )
            model_data["dirac_cl4_chiral_cii"]["zero_modes"].append(
                float(np.sum(np.abs(e_c4) < 1e-10))
            )

            # 5. DiracGlass Cl_4 Chiral with U(1) Peierls flux (breaks T, keeps {g5, D}=0 -> AIII / GUE!)
            phi = rng.uniform(0.0, 2.0 * math.pi, size=nb)
            phase = np.exp(1j * phi)
            b_aiii = b_c4 * phase[:, None, None]
            D_aiii = np.zeros((N, N, 4, 4), dtype=np.complex128)
            D_aiii[iu, ju] = b_aiii
            D_aiii[ju, iu] = np.conj(np.swapaxes(b_aiii, -1, -2))
            D_aiii = D_aiii.transpose(0, 2, 1, 3).reshape(4 * N, 4 * N)
            e_aiii = np.linalg.eigvalsh(D_aiii)
            pair_aiii = float(np.max(np.abs(e_aiii + e_aiii[::-1])))
            pos_aiii = np.sort(e_aiii[e_aiii > 1e-10])
            b_pos_aiii = _bulk_slice(e_aiii, chiral=True)
            rv = _mean_r_ratio(b_pos_aiii)
            model_data["dirac_cl4_chiral_aiii"]["r_vals"].extend(rv.tolist())
            model_data["dirac_cl4_chiral_aiii"]["r_means"].append(float(np.mean(rv)))
            model_data["dirac_cl4_chiral_aiii"]["chiral_pair_res"].append(pair_aiii)
            delta_aiii = float(np.mean(np.diff(b_pos_aiii)))
            model_data["dirac_cl4_chiral_aiii"]["rho0_ratio"].append(
                float(np.sum(np.abs(e_aiii) < 0.5 * delta_aiii))
            )
            model_data["dirac_cl4_chiral_aiii"]["lam1_over_delta"].append(
                float(pos_aiii[0] / delta_aiii)
            )
            model_data["dirac_cl4_chiral_aiii"]["zero_modes"].append(
                float(np.sum(np.abs(e_aiii) < 1e-10))
            )

        row: dict[str, Any] = {}
        for m, d in model_data.items():
            rm = np.array(d["r_means"], dtype=np.float64)
            entry: dict[str, Any] = {
                "r_mean": round(float(np.mean(rm)), 4),
                "r_sem": round(float(np.std(rm, ddof=1) / math.sqrt(len(rm))), 4),
                "r_closest_class": min(
                    ("Poisson", "GOE", "GUE", "GSE"),
                    key=lambda k: abs(float(np.mean(rm)) - R_REF[k]),
                ),
                "rho0_count_within_half_delta": round(float(np.mean(d["rho0_ratio"])), 4),
                "lam1_over_delta_mean": round(float(np.mean(d["lam1_over_delta"])), 4),
                "lam1_over_delta_sem": round(
                    float(np.std(d["lam1_over_delta"], ddof=1) / math.sqrt(len(d["lam1_over_delta"]))), 4
                ),
            }
            if d["kramers_max_split"]:
                entry["kramers_max_split"] = float(np.max(d["kramers_max_split"]))
            if d["chiral_pair_res"]:
                entry["chiral_pair_max_residual"] = float(np.max(d["chiral_pair_res"]))
                entry["mean_exact_zero_modes"] = round(float(np.mean(d["zero_modes"])), 4)
            row[m] = entry
        results[str(N)] = row

    # Topological chiral zero-mode index test (N_+ = 18, N_- = 16 -> 2 quaternionic = 4 exact zero modes)
    rng_idx = np.random.default_rng(seed + 999)
    n_p, n_m = 18, 16  # 2x2 quaternionic blocks each => 36 vs 32 complex chiral modes => |36-32|=4 zero modes
    B_q = np.zeros((n_p, n_m, 2, 2), dtype=np.complex128)
    for i in range(n_p):
        for j in range(n_m):
            v = rng_idx.standard_normal(4)
            B_q[i, j] = v[0] * i2 - 1j * (v[1] * paulis[0] + v[2] * paulis[1] + v[3] * paulis[2])
    B_mat = B_q.transpose(0, 2, 1, 3).reshape(2 * n_p, 2 * n_m)
    D_idx = np.block(
        [
            [np.zeros((2 * n_p, 2 * n_p)), B_mat],
            [B_mat.conj().T, np.zeros((2 * n_m, 2 * n_m))],
        ]
    )
    e_idx = np.linalg.eigvalsh(D_idx)
    n_zero_obs = int(np.sum(np.abs(e_idx) < 1e-10))
    pos_idx = np.sort(e_idx[e_idx > 1e-10])
    # Also check Kramers degeneracy of imbalanced CII operator
    _, k_split_idx = _collapse_kramers(pos_idx)

    return {
        "reference_r": R_REF,
        "sizes": sizes,
        "n_realizations": n_realizations,
        "by_N": results,
        "topological_index_check": {
            "N_plus_dim": 2 * n_p,
            "N_minus_dim": 2 * n_m,
            "expected_zero_modes": abs(2 * n_p - 2 * n_m),
            "observed_zero_modes": n_zero_obs,
            "nonzero_kramers_max_split": k_split_idx,
            "pass": n_zero_obs == abs(2 * n_p - 2 * n_m),
        },
    }


# ----------------------------------------------------------------------
# Numba-accelerated Parallel Tempering + Overrelaxation Monte Carlo
# ----------------------------------------------------------------------


@njit
def _pt_ising_sample(
    J: np.ndarray, betas: np.ndarray, n_sweeps: int, n_burn: int, seed: int
) -> np.ndarray:
    """Run 1 PT ladder for Ising SK; returns spin config at lowest T (betas[0])."""
    np.random.seed(seed)
    N = J.shape[0]
    nT = betas.shape[0]
    spins = np.empty((nT, N), dtype=np.float64)
    fields = np.zeros((nT, N), dtype=np.float64)
    energies = np.zeros(nT, dtype=np.float64)

    for t in range(nT):
        for i in range(N):
            spins[t, i] = 1.0 if np.random.random() < 0.5 else -1.0
        for i in range(N):
            h = 0.0
            for j in range(N):
                h += J[i, j] * spins[t, j]
            fields[t, i] = h
        e = 0.0
        for i in range(N):
            e -= 0.5 * spins[t, i] * fields[t, i]
        energies[t] = e

    total = n_burn + n_sweeps
    for sw in range(total):
        for t in range(nT):
            beta = betas[t]
            for _ in range(N):
                i = np.random.randint(0, N)
                s_old = spins[t, i]
                dE = 2.0 * s_old * fields[t, i]
                if dE <= 0.0 or np.random.random() < math.exp(-beta * dE):
                    spins[t, i] = -s_old
                    energies[t] += dE
                    ds = -2.0 * s_old
                    for j in range(N):
                        fields[t, j] += J[j, i] * ds
        # Replica exchange sweep (even-odd alternating)
        start = sw & 1
        for t in range(start, nT - 1, 2):
            db = betas[t] - betas[t + 1]
            de = energies[t] - energies[t + 1]
            arg = db * de
            if arg >= 0.0 or np.random.random() < math.exp(arg):
                for i in range(N):
                    tmp = spins[t, i]
                    spins[t, i] = spins[t + 1, i]
                    spins[t + 1, i] = tmp
                    tmpf = fields[t, i]
                    fields[t, i] = fields[t + 1, i]
                    fields[t + 1, i] = tmpf
                tmpe = energies[t]
                energies[t] = energies[t + 1]
                energies[t + 1] = tmpe
    return spins[0].copy()


@njit
def _pt_vector_ising_style_sample(
    G: np.ndarray, betas: np.ndarray, scale: float, n_sweeps: int, n_burn: int, seed: int
) -> np.ndarray:
    """Run 1 PT ladder for m-component spins on S^{m-1} with symmetric orthogonal links G[i,j] (N,N,m,m).

    Covers Heisenberg (m=3, G_ij = J_ij I_3), Cl_3 (m=4), and Cl_4 (m=8) identically!
    Hamiltonian: H = -scale * sum_{i<j} x_i^T G_{ij} x_j.
    Includes exact Metropolis updates + energy-conserving microcanonical overrelaxation.
    """
    np.random.seed(seed)
    N = G.shape[0]
    m = G.shape[2]
    nT = betas.shape[0]
    spins = np.empty((nT, N, m), dtype=np.float64)
    fields = np.zeros((nT, N, m), dtype=np.float64)
    energies = np.zeros(nT, dtype=np.float64)

    for t in range(nT):
        for i in range(N):
            norm2 = 0.0
            for a in range(m):
                v = np.random.standard_normal()
                spins[t, i, a] = v
                norm2 += v * v
            inv_n = 1.0 / math.sqrt(norm2)
            for a in range(m):
                spins[t, i, a] *= inv_n
        for i in range(N):
            for a in range(m):
                h = 0.0
                for j in range(N):
                    if j == i:
                        continue
                    for b in range(m):
                        h += G[i, j, a, b] * spins[t, j, b]
                fields[t, i, a] = scale * h
        e = 0.0
        for i in range(N):
            dot = 0.0
            for a in range(m):
                dot += spins[t, i, a] * fields[t, i, a]
            e -= 0.5 * dot
        energies[t] = e

    prop = np.empty(m, dtype=np.float64)
    dx = np.empty(m, dtype=np.float64)
    total = n_burn + n_sweeps
    for sw in range(total):
        for t in range(nT):
            beta = betas[t]
            step_sigma = 0.55 / math.sqrt(beta) if beta > 0.5 else 0.9
            # 1 Metropolis sweep (adaptive local move + occasional global proposal)
            for i in range(N):
                use_global = (sw & 3) == 0 and (i & 3) == 0
                norm2 = 0.0
                if use_global:
                    for a in range(m):
                        v = np.random.standard_normal()
                        prop[a] = v
                        norm2 += v * v
                else:
                    for a in range(m):
                        v = spins[t, i, a] + step_sigma * np.random.standard_normal()
                        prop[a] = v
                        norm2 += v * v
                inv_n = 1.0 / math.sqrt(norm2)
                dot_new = 0.0
                dot_old = 0.0
                for a in range(m):
                    prop[a] *= inv_n
                    dot_new += prop[a] * fields[t, i, a]
                    dot_old += spins[t, i, a] * fields[t, i, a]
                dE = -(dot_new - dot_old)
                if dE <= 0.0 or np.random.random() < math.exp(-beta * dE):
                    for a in range(m):
                        dx[a] = prop[a] - spins[t, i, a]
                        spins[t, i, a] = prop[a]
                    energies[t] += dE
                    for j in range(N):
                        if j == i:
                            continue
                        for a in range(m):
                            upd = 0.0
                            for b in range(m):
                                upd += G[j, i, a, b] * dx[b]
                            fields[t, j, a] += scale * upd
            # 1 Microcanonical overrelaxation sweep (exact energy conservation!)
            for i in range(N):
                h2 = 0.0
                xh = 0.0
                for a in range(m):
                    hval = fields[t, i, a]
                    h2 += hval * hval
                    xh += spins[t, i, a] * hval
                if h2 > 1e-24:
                    coef = 2.0 * xh / h2
                    for a in range(m):
                        p = coef * fields[t, i, a] - spins[t, i, a]
                        dx[a] = p - spins[t, i, a]
                        spins[t, i, a] = p
                    for j in range(N):
                        if j == i:
                            continue
                        for a in range(m):
                            upd = 0.0
                            for b in range(m):
                                upd += G[j, i, a, b] * dx[b]
                            fields[t, j, a] += scale * upd
        # Replica exchange sweep
        start = sw & 1
        for t in range(start, nT - 1, 2):
            db = betas[t] - betas[t + 1]
            de = energies[t] - energies[t + 1]
            arg = db * de
            if arg >= 0.0 or np.random.random() < math.exp(arg):
                for i in range(N):
                    for a in range(m):
                        tmp = spins[t, i, a]
                        spins[t, i, a] = spins[t + 1, i, a]
                        spins[t + 1, i, a] = tmp
                        tmpf = fields[t, i, a]
                        fields[t, i, a] = fields[t + 1, i, a]
                        fields[t + 1, i, a] = tmpf
                tmpe = energies[t]
                energies[t] = energies[t + 1]
                energies[t + 1] = tmpe
    return spins[0].copy()


@njit
def _link_energy_vec(x: np.ndarray, G: np.ndarray, iu: np.ndarray, ju: np.ndarray) -> np.ndarray:
    nb = iu.shape[0]
    m = x.shape[1]
    out = np.empty(nb, dtype=np.float64)
    for k in range(nb):
        i = iu[k]
        j = ju[k]
        s = 0.0
        for a in range(m):
            acc = 0.0
            for b in range(m):
                acc += G[i, j, a, b] * x[j, b]
            s += x[i, a] * acc
        out[k] = s
    return out


def _ultrametric_stats(dist_triples: np.ndarray, rng: np.random.Generator, all_dists: np.ndarray) -> dict[str, Any]:
    """Compute KHY ultrametricity violation index K = (d3 - d2) / (d3 - d1) and shuffled null."""
    # dist_triples shape (M, 3)
    s = np.sort(dist_triples, axis=1)
    d1, d2, d3 = s[:, 0], s[:, 1], s[:, 2]
    span = d3 - d1
    mask = span > 0.02
    if int(np.sum(mask)) < 10:
        return {
            "n_triples": int(len(d1)),
            "n_nondeg": int(np.sum(mask)),
            "K_khy_mean": None,
            "K_khy_sem": None,
            "d_ultra_raw_mean": round(float(np.mean(d3 - d2)), 5),
            "K_null_mean": None,
            "K_ratio_vs_null": None,
        }
    k_vals = (d3[mask] - d2[mask]) / span[mask]
    # Shuffled marginal null: sample 3 independent distances from pooled marginal distribution
    n_null = max(5000, len(dist_triples) * 5)
    null_t = rng.choice(all_dists, size=(n_null, 3), replace=True)
    sn = np.sort(null_t, axis=1)
    span_n = sn[:, 2] - sn[:, 0]
    mask_n = span_n > 0.02
    k_null = (sn[mask_n, 2] - sn[mask_n, 1]) / span_n[mask_n]
    km = float(np.mean(k_vals))
    kn = float(np.mean(k_null))
    return {
        "n_triples": int(len(d1)),
        "n_nondeg": int(np.sum(mask)),
        "K_khy_mean": round(km, 4),
        "K_khy_sem": round(float(np.std(k_vals, ddof=1) / math.sqrt(len(k_vals))), 4),
        "d_ultra_raw_mean": round(float(np.mean(d3 - d2)), 5),
        "d_ultra_norm_by_d3": round(float(np.mean((d3[mask] - d2[mask]) / np.maximum(d3[mask], 1e-8))), 4),
        "K_null_mean": round(kn, 4),
        "K_ratio_vs_null": round(km / kn, 4) if kn > 1e-8 else None,
    }


def _mc_worker_one_sample(args: tuple[str, int, int, int, int, int, np.ndarray]) -> dict[str, Any]:
    model, N, sample_idx, n_replicas, n_burn, n_sweeps, betas = args
    seed_base = 1000003 * (sample_idx + 1) + 7919 * N + sum(ord(c) for c in model)
    rng = np.random.default_rng(seed_base)
    iu, ju = np.triu_indices(N, k=1)
    J_raw = rng.normal(0.0, 1.0 / math.sqrt(N), size=len(iu))

    tri_idx = [(a, b, c) for a in range(n_replicas) for b in range(a + 1, n_replicas) for c in range(b + 1, n_replicas)]
    pair_idx = [(a, b) for a in range(n_replicas) for b in range(a + 1, n_replicas)]

    if model == "ising_sk":
        J = np.zeros((N, N), dtype=np.float64)
        J[iu, ju] = J_raw
        J[ju, iu] = J_raw
        reps = [_pt_ising_sample(J, betas, n_sweeps, n_burn, seed_base + 31 * r) for r in range(n_replicas)]
        # Link overlap (strictly Z2 invariant) and |q_ab|
        q_mat = np.eye(n_replicas)
        ql_mat = np.eye(n_replicas)
        links = [s[iu] * s[ju] for s in reps]
        for a, b in pair_idx:
            q_mat[a, b] = q_mat[b, a] = float(abs(np.mean(reps[a] * reps[b])))
            ql_mat[a, b] = ql_mat[b, a] = float(np.mean(links[a] * links[b]))
        q_site_vals = [q_mat[a, b] for a, b in pair_idx]
        q_link_vals = [ql_mat[a, b] for a, b in pair_idx]
        d_tri_site = [[math.sqrt(max(0.0, 2.0 * (1.0 - q_mat[a, b]))),
                       math.sqrt(max(0.0, 2.0 * (1.0 - q_mat[b, c]))),
                       math.sqrt(max(0.0, 2.0 * (1.0 - q_mat[a, c])))] for a, b, c in tri_idx]
        d_tri_link = [[math.sqrt(max(0.0, 2.0 * (1.0 - ql_mat[a, b]))),
                       math.sqrt(max(0.0, 2.0 * (1.0 - ql_mat[b, c]))),
                       math.sqrt(max(0.0, 2.0 * (1.0 - ql_mat[a, c])))] for a, b, c in tri_idx]
        return {
            "q_site": q_site_vals,
            "q_link": q_link_vals,
            "d_tri_site": d_tri_site,
            "d_tri_link": d_tri_link,
            "chiral_condensate": [],
        }

    # Continuous models: build G[i,j,a,b]
    if model == "heisenberg_sk":
        m = 3
        scale = 3.0
        G = np.zeros((N, N, m, m), dtype=np.float64)
        eye_m = np.eye(m, dtype=np.float64)
        G[iu, ju] = J_raw[:, None, None] * eye_m[None, :, :]
        G[ju, iu] = G[iu, ju]
    elif model == "dirac_cl3":
        m = 4
        scale = 4.0
        paulis = _paulis_np()
        u = rng.standard_normal((len(iu), 3))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        G = np.zeros((N, N, m, m), dtype=np.float64)
        for k in range(len(iu)):
            gam = u[k, 0] * paulis[0] + u[k, 1] * paulis[1] + u[k, 2] * paulis[2]
            mat = J_raw[k] * _gamma_to_real_o2d(gam)
            i, j = iu[k], ju[k]
            G[i, j] = mat
            G[j, i] = mat
    elif model == "dirac_cl4":
        m = 8
        scale = 8.0
        gammas, g5 = _weyl_cl4_np()
        a4 = rng.standard_normal((len(iu), 4))
        a4 /= np.linalg.norm(a4, axis=-1, keepdims=True)
        G = np.zeros((N, N, m, m), dtype=np.float64)
        for k in range(len(iu)):
            gam = (
                a4[k, 0] * gammas[0]
                + a4[k, 1] * gammas[1]
                + a4[k, 2] * gammas[2]
                + a4[k, 3] * gammas[3]
            )
            mat = J_raw[k] * _gamma_to_real_o2d(gam)
            i, j = iu[k], ju[k]
            G[i, j] = mat
            G[j, i] = mat
    else:
        raise ValueError(f"Unknown model: {model}")

    # Normalize bond energy direction G_dir = sign/unit for link overlap (exclude J_ij amplitude bias)
    G_unit = np.zeros_like(G)
    nz = np.abs(J_raw) > 1e-15
    for k in range(len(iu)):
        if nz[k]:
            i, j = iu[k], ju[k]
            G_unit[i, j] = G[i, j] / J_raw[k]
            G_unit[j, i] = G_unit[i, j]

    reps = [
        _pt_vector_ising_style_sample(G, betas, scale, n_sweeps, n_burn, seed_base + 31 * r)
        for r in range(n_replicas)
    ]
    links = [_link_energy_vec(x, G_unit, iu, ju) for x in reps]
    link_norms = [float(np.linalg.norm(lk)) for lk in links]

    q_mat = np.eye(n_replicas)
    ql_mat = np.eye(n_replicas)
    chiral_cond: list[float] = []
    if model == "dirac_cl4":
        # Chiral condensate per replica: (1/N) sum_i <Psi_i, gamma_5 Psi_i>
        # In Weyl basis, gamma_5 = diag(+1,+1,-1,-1)
        for x in reps:
            psi = x[:, :4] + 1j * x[:, 4:]
            c_vals = np.sum(np.abs(psi[:, :2]) ** 2, axis=1) - np.sum(np.abs(psi[:, 2:]) ** 2, axis=1)
            chiral_cond.append(float(np.mean(c_vals)))

    for a, b in pair_idx:
        if model == "heisenberg_sk":
            # O(3)-invariant tensor overlap sqrt(3) * || (1/N) sum_i S_i^a S_i^{b,T} ||_F
            Qab = (reps[a].T @ reps[b]) / float(N)
            q_mat[a, b] = q_mat[b, a] = float(min(1.0, math.sqrt(3.0) * np.linalg.norm(Qab)))
        else:
            # U(1)_V-invariant complex spinor overlap |(1/N) sum_i <Psi_i^a, Psi_i^b>|
            d_c = m // 2
            pa = reps[a][:, :d_c] + 1j * reps[a][:, d_c:]
            pb = reps[b][:, :d_c] + 1j * reps[b][:, d_c:]
            q_mat[a, b] = q_mat[b, a] = float(abs(np.mean(np.sum(np.conj(pa) * pb, axis=1))))
        den = max(link_norms[a] * link_norms[b], 1e-12)
        ql_mat[a, b] = ql_mat[b, a] = float(np.clip(np.dot(links[a], links[b]) / den, -1.0, 1.0))

    d_tri_site = [
        [
            math.sqrt(max(0.0, 2.0 * (1.0 - q_mat[a, b]))),
            math.sqrt(max(0.0, 2.0 * (1.0 - q_mat[b, c]))),
            math.sqrt(max(0.0, 2.0 * (1.0 - q_mat[a, c]))),
        ]
        for a, b, c in tri_idx
    ]
    d_tri_link = [
        [
            math.sqrt(max(0.0, 2.0 * (1.0 - ql_mat[a, b]))),
            math.sqrt(max(0.0, 2.0 * (1.0 - ql_mat[b, c]))),
            math.sqrt(max(0.0, 2.0 * (1.0 - ql_mat[a, c]))),
        ]
        for a, b, c in tri_idx
    ]
    return {
        "q_site": [q_mat[a, b] for a, b in pair_idx],
        "q_link": [ql_mat[a, b] for a, b in pair_idx],
        "d_tri_site": d_tri_site,
        "d_tri_link": d_tri_link,
        "chiral_condensate": chiral_cond,
    }


def _warmup_numba() -> None:
    J = np.zeros((4, 4), dtype=np.float64)
    G = np.zeros((4, 4, 3, 3), dtype=np.float64)
    betas = np.array([2.0, 1.0], dtype=np.float64)
    _pt_ising_sample(J, betas, 2, 2, 1)
    _pt_vector_ising_style_sample(G, betas, 3.0, 2, 2, 1)
    x = np.ones((4, 3), dtype=np.float64)
    iu, ju = np.triu_indices(4, k=1)
    _link_energy_vec(x, G, iu, ju)


def run_mc_experiment(
    sizes: list[int] | None = None,
    n_realizations: int = 50,
    n_replicas: int = 6,
    max_workers: int = 8,
    seed: int = 202603,
) -> dict[str, Any]:
    if sizes is None:
        sizes = [16, 24, 32, 48]
    _warmup_numba()
    temps = np.geomspace(0.40, 1.40, 8)
    betas = 1.0 / temps
    models = ["ising_sk", "heisenberg_sk", "dirac_cl3", "dirac_cl4"]
    rng_null = np.random.default_rng(seed)

    # Sweep counts scaled conservatively to equilibrate well in PT + overrelaxation
    results: dict[str, Any] = {}
    for N in sizes:
        n_burn_is, n_sw_is = (1600, 500) if N <= 32 else (2000, 600)
        n_burn_vec, n_sw_vec = (650, 250) if N <= 24 else ((550, 200) if N == 32 else (450, 180))
        row: dict[str, Any] = {}
        for model in models:
            t_m = time.perf_counter()
            if model == "ising_sk":
                nb, ns = n_burn_is, n_sw_is
            elif model == "dirac_cl4" and N == 48:
                nb, ns = 420, 160
            else:
                nb, ns = n_burn_vec, n_sw_vec
            tasks = [(model, N, s, n_replicas, nb, ns, betas) for s in range(n_realizations)]
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                outs = list(ex.map(_mc_worker_one_sample, tasks))

            q_site = np.concatenate([o["q_site"] for o in outs])
            q_link = np.concatenate([o["q_link"] for o in outs])
            d_tri_site = np.concatenate([o["d_tri_site"] for o in outs], axis=0)
            d_tri_link = np.concatenate([o["d_tri_link"] for o in outs], axis=0)
            all_d_site = d_tri_site.ravel()
            all_d_link = d_tri_link.ravel()

            entry: dict[str, Any] = {
                "n_realizations": n_realizations,
                "n_replicas_per_sample": n_replicas,
                "T_min": round(float(temps[0]), 3),
                "n_temperatures": len(temps),
                "sweeps_burn_prod": [nb, ns],
                "q_site_mean": round(float(np.mean(q_site)), 4),
                "q_site_std": round(float(np.std(q_site)), 4),
                "q_link_mean": round(float(np.mean(q_link)), 4),
                "q_link_std": round(float(np.std(q_link)), 4),
                "ultrametric_site": _ultrametric_stats(d_tri_site, rng_null, all_d_site),
                "ultrametric_link": _ultrametric_stats(d_tri_link, rng_null, all_d_link),
                "elapsed_sec": round(time.perf_counter() - t_m, 2),
            }
            if model == "dirac_cl4":
                cc = np.concatenate([o["chiral_condensate"] for o in outs])
                entry["chiral_condensate_mean"] = round(float(np.mean(cc)), 4)
                entry["chiral_condensate_abs_mean"] = round(float(np.mean(np.abs(cc))), 4)
            row[model] = entry
            print(
                f"  [MC] N={N:2d} {model:14s} q_site={entry['q_site_mean']:.3f} "
                f"q_link={entry['q_link_mean']:.3f} "
                f"K_link={entry['ultrametric_link']['K_khy_mean']} "
                f"(null={entry['ultrametric_link']['K_null_mean']}) "
                f"in {entry['elapsed_sec']}s",
                flush=True,
            )
        results[str(N)] = row

    return {
        "temperatures": [round(float(t), 4) for t in temps],
        "sizes": sizes,
        "by_N": results,
    }


def run_dirac_glass_suite(n_realizations: int = 50, max_workers: int = 8) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[DiracGlass] Running non-Abelian plaquette holonomy experiment...", flush=True)
    holonomy = run_plaquette_holonomy_experiment()
    print("[DiracGlass] Running exact chiral spectral RMT diagonalization...", flush=True)
    spectral = run_spectral_experiment(sizes=[16, 24, 32, 48], n_realizations=n_realizations)
    print("[DiracGlass] Running Parallel Tempering + overrelaxation MC...", flush=True)
    mc = run_mc_experiment(
        sizes=[16, 24, 32, 48], n_realizations=n_realizations, n_replicas=6, max_workers=max_workers
    )
    return {
        "experiment": "DiracGlass_Clifford_Chiral_Spin_Glass",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "plaquette_holonomy": holonomy,
        "spectral_rmt": spectral,
        "parallel_tempering_mc": mc,
    }


if __name__ == "__main__":
    res = run_dirac_glass_suite(n_realizations=50, max_workers=8)
    out = Path(__file__).parent / "dirac_glass_results.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[DiracGlass] Saved {out} in {res['elapsed_sec']}s")
