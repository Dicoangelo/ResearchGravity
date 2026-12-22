"""AION Grand Unification package for ResearchGravity.

Packages the Round-2 hardened Dream Council engines and coupled AION runtime:
- PerelmanGate (`perelman_gate.py`): Ricci-Gauge flow and O(d+k) dimension-lift surgery
- HoloCode (`holocode_memory.py`): GF(2) HGP/toric, Fibonacci interleaver, Parisi ultrametric,
  and continuous Parseval harmonic-frame context codes
- AutoGenesis (`autogenesis_reactor.py`): Epistemic Reaction Network, Feinberg deficiency,
  and Hordijk-Steel Max-E-RAF with Lawvere exteriority
- AION (`aion_engine.py`): Coupled 5-arm simulation and frontier blueprint execution
- Phase-3 Applied Engines:
  - ExpanderCS & AION-Shield (`expandercs.py`, `proofs_expandercs.py`, `aion_shield.py`)
  - TokaLCS (`tokalcs.py`)
  - DiracGlass & SYK-RIP (`dirac_glass.py`, `syk_sensing.py`, `proofs_syk_clifford.py`)
  - RicciDiff (`riccidiff.py`, `proofs_riccidiff.py`)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .aion_engine import (
    ARM_CONFIGS,
    ARMS,
    AIONSharedCodecs,
    ArmConfig,
    build_real_arxiv_frame,
    execute_frontier_blueprint,
    simulate_single_trial,
)
from .autogenesis_reactor import (
    EpistemicReaction,
    EpistemicReactionNetwork,
    build_concept_home_silos,
    compute_catalyst_graph_metrics,
    silo_js_divergence,
    simulate_eraf_percolation,
)
from .holocode_memory import (
    PHI,
    PHI_INV,
    ContinuousHoloCode,
    HoloCodeComplex,
    ParisiUltrametricHoloCode,
    UltrametricTier,
    build_hgp_complex,
    build_toric_holocode,
    burst_spread_metric,
    cyclic_bidiagonal_matrix,
    extended_hamming_8_4_4_matrix,
    fibonacci_interleaver,
    gf2_nullspace,
    gf2_rank,
    gf2_rowspace,
    gf2_rref,
    gf2_solve,
    hamming_7_4_3_matrix,
    invert_perm,
    periodic_interleaver,
    repetition_3x_all_survive,
    repetition_3x_fraction_survive,
    repetition_parity_matrix,
    uncoded_all_survive,
    uncoded_fraction_survive,
)
from .perelman_gate import (
    GaugeGraph,
    LiftedGaugeGraph,
    baseline_greedy_edge_drop,
    baseline_naive_flat_averaging,
    cycle_landauer_bound,
    dirichlet_heat_flow,
    gauge_alignment_flow,
    holonomy_angles,
    holonomy_defect,
    perelman_surgery,
    polar_orthogonal,
    random_orthogonal,
    random_reflection,
    random_so_rotation,
    subrank_projection_residual,
)


def run_aion_prove() -> dict[str, Any]:
    """Run all 4 AION/Dream Z3+SymPy proof suites without writing files to disk."""
    from . import (
        aion_coupled_proofs,
        proofs_autogenesis,
        proofs_holocode,
        proofs_thermo_gauge,
    )

    t0 = time.perf_counter()
    pg = proofs_thermo_gauge.run_all_proofs(write_json=False)
    hc = proofs_holocode.run_all_proofs(write_json=False)
    ag = proofs_autogenesis.run_all_proofs(write_json=False)
    ai = aion_coupled_proofs.run_all_proofs(write_json=False)

    suites = {
        "thermo_gauge": {
            "total_checks": int(pg["totals"]["total_checks"]),
            "total_passed": int(pg["totals"]["total_passed"]),
            "z3_passed": int(pg["totals"]["z3_passed"]),
            "z3_total": int(pg["totals"]["z3_total"]),
            "sympy_passed": int(pg["totals"]["sympy_passed"]),
            "sympy_total": int(pg["totals"]["sympy_total"]),
            "all_passed": bool(pg["totals"]["all_proved"]),
        },
        "holocode": {
            "total_checks": int(hc["summary"]["total_checks"]),
            "total_passed": int(hc["summary"]["total_passed"]),
            "z3_passed": int(hc["summary"]["z3_passed"]),
            "z3_total": int(hc["summary"]["z3_total"]),
            "sympy_passed": int(hc["summary"]["sympy_passed"]),
            "sympy_total": int(hc["summary"]["sympy_total"]),
            "all_passed": bool(hc["summary"]["all_passed"]),
        },
        "autogenesis": {
            "total_checks": int(ag["total_proofs"]),
            "total_passed": int(ag["total_passed"]),
            "z3_passed": int(ag["z3_proofs"]),
            "z3_total": int(ag["z3_proofs"]),
            "sympy_passed": int(ag["sympy_proofs"]),
            "sympy_total": int(ag["sympy_proofs"]),
            "all_passed": bool(ag["all_passed"]),
        },
        "aion_coupled": {
            "total_checks": int(ai["totals"]["total_checks"]),
            "total_passed": int(ai["totals"]["total_passed"]),
            "z3_passed": int(ai["totals"]["z3_passed"]),
            "z3_total": int(ai["totals"]["z3_total"]),
            "sympy_passed": int(ai["totals"]["sympy_passed"]),
            "sympy_total": int(ai["totals"]["sympy_total"]),
            "all_passed": bool(ai["totals"]["all_proved"]),
        },
    }

    totals = {
        "total_checks": sum(s["total_checks"] for s in suites.values()),
        "total_passed": sum(s["total_passed"] for s in suites.values()),
        "z3_passed": sum(s["z3_passed"] for s in suites.values()),
        "z3_total": sum(s["z3_total"] for s in suites.values()),
        "sympy_passed": sum(s["sympy_passed"] for s in suites.values()),
        "sympy_total": sum(s["sympy_total"] for s in suites.values()),
    }
    all_passed = all(s["all_passed"] for s in suites.values()) and (
        totals["total_passed"] == totals["total_checks"]
    )
    return {
        "schema": "researchgravity.aion_prove.v1",
        "all_passed": all_passed,
        "z3_version": ai["z3_version"],
        "sympy_version": ai["sympy_version"],
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "totals": totals,
        "suites": suites,
    }


def run_aion_demo(
    n_trials: int = 10,
    n_generations: int = 8,
    compaction_p: float = 0.35,
    lambda_ext: float = 2.0,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Run a fast deterministic coupled 5-arm AION demo."""
    t0 = time.perf_counter()
    codecs = AIONSharedCodecs(toric_L=5, interleaver="fibonacci")
    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm_idx, arm in enumerate(ARMS):
        rng = np.random.default_rng(seed + arm_idx * 1009)
        trials = [
            simulate_single_trial(
                arm=arm,
                codecs=codecs,
                rng=rng,
                n_generations=n_generations,
                lambda_ext=lambda_ext,
                compaction_p=compaction_p,
            )
            for _ in range(n_trials)
        ]
        survived_count = sum(1 for tr in trials if tr["survived_final"])
        max_post_phi = max(
            (step["post_surgery_phi"] for tr in trials for step in tr["history"]),
            default=0.0,
        )
        arm_summaries[arm] = {
            "n_trials": n_trials,
            "survived_count": survived_count,
            "survival_rate": round(survived_count / float(n_trials), 4),
            "mean_final_active_novel": round(
                float(np.mean([tr["final_active_novel"] for tr in trials])), 4
            ),
            "mean_final_seed_alive": round(
                float(np.mean([tr["final_seed_alive"] for tr in trials])), 4
            ),
            "mean_cum_bits_erased": round(
                float(np.mean([tr["cum_bits_erased"] for tr in trials])), 6
            ),
            "max_post_surgery_phi": float(max_post_phi),
            "mean_final_concept_dim": round(
                float(np.mean([tr["final_concept_dim"] for tr in trials])), 4
            ),
            "mean_cum_delta_ep": round(
                float(np.mean([tr["cum_delta_ep"] for tr in trials])), 4
            ),
        }

    return {
        "schema": "researchgravity.aion_demo.v1",
        "config": {
            "n_trials": n_trials,
            "n_generations": n_generations,
            "compaction_p": compaction_p,
            "lambda_ext": lambda_ext,
            "seed": seed,
            "erasure_mode": "contiguous_burst",
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "arms": arm_summaries,
    }


from .tokalcs import run_tokalcs_demo


def run_aion_prove_all(with_omega: bool = False) -> dict[str, Any]:
    """Run all 8 AION Z3+SymPy proof suites (182 checks), optionally plus Omega (219 total)."""
    from . import proofs_expandercs, proofs_riccidiff, proofs_syk_clifford, tokalcs

    t0 = time.perf_counter()
    core = run_aion_prove()
    suites: dict[str, dict[str, Any]] = dict(core["suites"])

    exp = proofs_expandercs.run_all_proofs(write_json=False)
    suites["expandercs"] = {
        "total_checks": int(exp["summary"]["total"]),
        "total_passed": int(exp["summary"]["passed"]),
        "z3_passed": int(exp["summary"]["z3_passed"]),
        "z3_total": int(exp["summary"]["z3_total"]),
        "sympy_passed": int(exp["summary"]["sympy_passed"]),
        "sympy_total": int(exp["summary"]["sympy_total"]),
        "all_passed": int(exp["summary"]["passed"]) == int(exp["summary"]["total"]),
    }

    tok = tokalcs.run_all_proofs(write_json=False)
    suites["tokalcs"] = {
        "total_checks": int(tok["total_proofs"]),
        "total_passed": int(sum(1 for p in tok["proofs"] if p["status"] == "PROVED")),
        "z3_passed": int(tok["z3_proofs"]),
        "z3_total": int(tok["z3_proofs"]),
        "sympy_passed": int(tok["sympy_proofs"]),
        "sympy_total": int(tok["sympy_proofs"]),
        "all_passed": bool(tok["all_proved"]),
    }

    syk = proofs_syk_clifford.run_all_proofs(write_json=False)
    suites["syk_clifford"] = {
        "total_checks": int(syk["total_proofs"]),
        "total_passed": int(syk["proved"]),
        "z3_passed": int(syk["z3_proofs"]),
        "z3_total": int(syk["z3_proofs"]),
        "sympy_passed": int(syk["sympy_proofs"]),
        "sympy_total": int(syk["sympy_proofs"]),
        "all_passed": int(syk["proved"]) == int(syk["total_proofs"]) and int(syk["failed"]) == 0,
    }

    ric = proofs_riccidiff.run_all_proofs(write_json=False, seal=False)
    ric_z3_total = sum(1 for p in ric["proofs"] if p["engine"] == "Z3")
    ric_z3_passed = sum(1 for p in ric["proofs"] if p["engine"] == "Z3" and p["status"] == "PROVED")
    ric_sp_total = sum(1 for p in ric["proofs"] if p["engine"] == "SymPy")
    ric_sp_passed = sum(1 for p in ric["proofs"] if p["engine"] == "SymPy" and p["status"] == "PROVED")
    ric_hyb_total = sum(1 for p in ric["proofs"] if p["engine"] == "SymPy+Z3")
    ric_hyb_passed = sum(1 for p in ric["proofs"] if p["engine"] == "SymPy+Z3" and p["status"] == "PROVED")
    suites["riccidiff"] = {
        "total_checks": int(ric["totals"]["total"]),
        "total_passed": int(ric["totals"]["passed"]),
        "z3_passed": ric_z3_passed,
        "z3_total": ric_z3_total,
        "sympy_passed": ric_sp_passed,
        "sympy_total": ric_sp_total,
        "hybrid_passed": ric_hyb_passed,
        "hybrid_total": ric_hyb_total,
        "all_passed": bool(ric["totals"]["all_proved"]),
    }

    aion_total = sum(s["total_checks"] for s in suites.values())
    aion_passed = sum(s["total_passed"] for s in suites.values())
    result: dict[str, Any] = {
        "schema": "researchgravity.aion_prove_all.v1",
        "with_omega": bool(with_omega),
        "all_passed": all(s["all_passed"] for s in suites.values()) and (aion_passed == aion_total),
        "z3_version": core["z3_version"],
        "sympy_version": core["sympy_version"],
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "totals": {
            "aion_checks": aion_total,
            "aion_passed": aion_passed,
            "total_checks": aion_total,
            "total_passed": aion_passed,
        },
        "suites": suites,
    }

    if with_omega:
        from ..compiler import run_prove_inventions

        omega = run_prove_inventions()
        core_sum = omega["suites"]["core_inventions"]["summary"]
        wg_sum = omega["suites"]["wilsongate"]["summary"]
        ds_sum = omega["suites"]["desitter_search"]["summary"]
        omega_total = int(core_sum["total_theorems"]) + int(wg_sum["proof_count"]) + int(ds_sum["total_z3_checks"])
        omega_passed = int(core_sum["passed"]) + (int(wg_sum["proof_count"]) if wg_sum["all_passed"] else 0) + int(ds_sum["passed_z3_checks"])
        suites["omega_inventions"] = {
            "total_checks": omega_total,
            "total_passed": omega_passed,
            "all_passed": bool(omega["all_passed"]),
            "core_theorems": int(core_sum["passed"]),
            "wilsongate_proofs": int(wg_sum["proof_count"]),
            "desitter_z3_checks": int(ds_sum["passed_z3_checks"]),
        }
        result["totals"]["omega_checks"] = omega_total
        result["totals"]["omega_passed"] = omega_passed
        result["totals"]["total_checks"] = aion_total + omega_total
        result["totals"]["total_passed"] = aion_passed + omega_passed
        result["all_passed"] = result["all_passed"] and bool(omega["all_passed"])
        result["elapsed_seconds"] = round(time.perf_counter() - t0, 3)

    return result


__all__ = [
    "ARM_CONFIGS",
    "ARMS",
    "AIONSharedCodecs",
    "ArmConfig",
    "ContinuousHoloCode",
    "EpistemicReaction",
    "EpistemicReactionNetwork",
    "GaugeGraph",
    "HoloCodeComplex",
    "LiftedGaugeGraph",
    "PHI",
    "PHI_INV",
    "ParisiUltrametricHoloCode",
    "UltrametricTier",
    "baseline_greedy_edge_drop",
    "baseline_naive_flat_averaging",
    "build_concept_home_silos",
    "build_hgp_complex",
    "build_real_arxiv_frame",
    "build_toric_holocode",
    "burst_spread_metric",
    "compute_catalyst_graph_metrics",
    "cycle_landauer_bound",
    "cyclic_bidiagonal_matrix",
    "dirichlet_heat_flow",
    "execute_frontier_blueprint",
    "extended_hamming_8_4_4_matrix",
    "fibonacci_interleaver",
    "gauge_alignment_flow",
    "gf2_nullspace",
    "gf2_rank",
    "gf2_rowspace",
    "gf2_rref",
    "gf2_solve",
    "hamming_7_4_3_matrix",
    "holonomy_angles",
    "holonomy_defect",
    "invert_perm",
    "perelman_surgery",
    "periodic_interleaver",
    "polar_orthogonal",
    "random_orthogonal",
    "random_reflection",
    "random_so_rotation",
    "repetition_3x_all_survive",
    "repetition_3x_fraction_survive",
    "repetition_parity_matrix",
    "run_aion_demo",
    "run_aion_prove",
    "run_aion_prove_all",
    "run_tokalcs_demo",
    "silo_js_divergence",
    "simulate_eraf_percolation",
    "simulate_single_trial",
    "subrank_projection_residual",
    "uncoded_all_survive",
    "uncoded_fraction_survive",
]
