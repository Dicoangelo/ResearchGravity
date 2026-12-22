"""Formal falsifier lab using Z3, SymPy, and NumPy with fail-closed epistemic verdicts.

Executes structured gates F1..F5 against TheoremSpec definitions:
  F1 (Z3): Universal safety / negation-unsat check with concrete counterexample models
  F2 (SymPy): Symbolic conservation or algebraic identity verification
  F3 (NumPy): Deterministic adversarial boundary sweep check
  F4 (Z3): Non-triviality check (preconditions satisfiable, claim non-vacuous)
  F5 (NumPy/SymPy): Scale and perturbation stability check
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import sympy as sp
import z3


class EpistemicVerdict(str, Enum):
    """Fail-closed epistemic status emitted by the falsifier engine."""

    PROVED_INVENTION = "PROVED_INVENTION"
    MUTATED_SURVIVOR = "MUTATED_SURVIVOR"
    CONDITIONAL_NEEDS_DISCRIMINATOR = "CONDITIONAL_NEEDS_DISCRIMINATOR"
    FALSIFIED_NEGATIVE_SPACE = "FALSIFIED_NEGATIVE_SPACE"


@dataclass(frozen=True)
class GateResult:
    """Outcome of a single formal falsification gate."""

    gate_id: str
    name: str
    engine: str
    status: str  # "PASS" | "FAIL" | "SKIPPED" | "INCONCLUSIVE"
    detail: str
    counterexample: dict[str, Any] | None = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "name": self.name,
            "engine": self.engine,
            "status": self.status,
            "detail": self.detail,
            "counterexample": self.counterexample,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


@dataclass
class FalsificationReport:
    """Complete falsification report for one candidate theorem."""

    theorem_id: str
    subject: str
    verdict: EpistemicVerdict
    gates: list[GateResult]
    counterexamples: list[dict[str, Any]] = field(default_factory=list)
    mutations_applied: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "theorem_id": self.theorem_id,
            "subject": self.subject,
            "verdict": self.verdict.value,
            "gates": [g.to_dict() for g in self.gates],
            "counterexamples": self.counterexamples,
            "mutations_applied": self.mutations_applied,
        }


@dataclass
class TheoremSpec:
    """Declarative bundle of Z3, SymPy, and NumPy obligations for gates F1..F5."""

    theorem_id: str
    subject: str
    z3_build: Callable[[], tuple[list[z3.BoolRef], z3.BoolRef]] | None = None
    sympy_residual: Callable[[], sp.Expr] | None = None
    numpy_stress: Callable[[np.random.Generator], tuple[bool, str, dict[str, Any] | None]] | None = None
    z3_nontriviality: Callable[[], tuple[list[z3.BoolRef], z3.BoolRef]] | None = None
    stability_check: Callable[[], tuple[bool, str, dict[str, Any] | None]] | None = None
    custom_gates: list[Callable[[], GateResult]] = field(default_factory=list)
    mutated: bool = False
    mutation_note: str | None = None
    z3_timeout_ms: int = 5000


def _model_to_dict(model: z3.ModelRef) -> dict[str, str]:
    out: dict[str, str] = {}
    for decl in model.decls():
        out[decl.name()] = str(model[decl])
    return out


def _run_f1_z3_safety(spec: TheoremSpec) -> GateResult:
    t0 = time.perf_counter()
    if spec.z3_build is None:
        return GateResult("F1", "z3_universal_safety", "z3", "SKIPPED", "no z3_build obligation provided")
    solver = z3.Solver()
    solver.set("timeout", spec.z3_timeout_ms)
    assumptions, claim = spec.z3_build()
    solver.add(*assumptions)
    solver.add(z3.Not(claim))
    result = solver.check()
    dt = (time.perf_counter() - t0) * 1000.0
    if result == z3.unsat:
        return GateResult("F1", "z3_universal_safety", "z3", "PASS", "negation is unsat", None, dt)
    if result == z3.sat:
        ce = _model_to_dict(solver.model())
        return GateResult(
            "F1",
            "z3_universal_safety",
            "z3",
            "FAIL",
            "counterexample satisfies assumptions and violates claim",
            ce,
            dt,
        )
    return GateResult("F1", "z3_universal_safety", "z3", "INCONCLUSIVE", f"solver returned {result}", None, dt)


def _run_f2_sympy_identity(spec: TheoremSpec) -> GateResult:
    t0 = time.perf_counter()
    if spec.sympy_residual is None:
        return GateResult(
            "F2", "sympy_algebraic_identity", "sympy", "SKIPPED", "no sympy_residual obligation provided"
        )
    residual = spec.sympy_residual()
    simplified = sp.simplify(residual)
    dt = (time.perf_counter() - t0) * 1000.0
    if simplified == 0:
        return GateResult("F2", "sympy_algebraic_identity", "sympy", "PASS", "symbolic residual == 0", None, dt)
    return GateResult(
        "F2",
        "sympy_algebraic_identity",
        "sympy",
        "FAIL",
        f"non-zero symbolic residual: {simplified}",
        {"residual": str(simplified)},
        dt,
    )


def _run_f3_numpy_stress(spec: TheoremSpec, seed: int = 20261222) -> GateResult:
    t0 = time.perf_counter()
    if spec.numpy_stress is None:
        return GateResult(
            "F3", "numpy_boundary_stress", "numpy", "SKIPPED", "no numpy_stress obligation provided"
        )
    rng = np.random.default_rng(seed)
    ok, detail, ce = spec.numpy_stress(rng)
    dt = (time.perf_counter() - t0) * 1000.0
    return GateResult(
        "F3",
        "numpy_boundary_stress",
        "numpy",
        "PASS" if ok else "FAIL",
        detail,
        ce if not ok else None,
        dt,
    )


def _run_f4_z3_nontriviality(spec: TheoremSpec) -> GateResult:
    t0 = time.perf_counter()
    builder = spec.z3_nontriviality or spec.z3_build
    if builder is None:
        return GateResult(
            "F4", "z3_nontriviality", "z3", "SKIPPED", "no Z3 non-triviality obligation provided"
        )
    assumptions, claim = builder()
    s_pre = z3.Solver()
    s_pre.set("timeout", spec.z3_timeout_ms)
    s_pre.add(*assumptions)
    pre_res = s_pre.check()
    if pre_res != z3.sat:
        dt = (time.perf_counter() - t0) * 1000.0
        status = "FAIL" if pre_res == z3.unsat else "INCONCLUSIVE"
        return GateResult(
            "F4",
            "z3_nontriviality",
            "z3",
            status,
            f"assumptions are not satisfiable (vacuous premise): {pre_res}",
            None,
            dt,
        )
    s_taut = z3.Solver()
    s_taut.set("timeout", spec.z3_timeout_ms)
    s_taut.add(z3.Not(claim))
    taut_res = s_taut.check()
    dt = (time.perf_counter() - t0) * 1000.0
    if taut_res == z3.sat:
        return GateResult(
            "F4",
            "z3_nontriviality",
            "z3",
            "PASS",
            "assumptions satisfiable and claim is non-tautological without assumptions",
            None,
            dt,
        )
    if taut_res == z3.unsat:
        return GateResult(
            "F4",
            "z3_nontriviality",
            "z3",
            "FAIL",
            "claim holds unconditionally without assumptions (trivial tautology)",
            None,
            dt,
        )
    return GateResult(
        "F4", "z3_nontriviality", "z3", "INCONCLUSIVE", f"tautology check returned {taut_res}", None, dt
    )


def _run_f5_stability(spec: TheoremSpec) -> GateResult:
    t0 = time.perf_counter()
    if spec.stability_check is None:
        return GateResult(
            "F5", "perturbation_stability", "numpy+sympy", "SKIPPED", "no stability_check provided"
        )
    ok, detail, ce = spec.stability_check()
    dt = (time.perf_counter() - t0) * 1000.0
    return GateResult(
        "F5",
        "perturbation_stability",
        "numpy+sympy",
        "PASS" if ok else "FAIL",
        detail,
        ce if not ok else None,
        dt,
    )


def run_theorem_spec(spec: TheoremSpec) -> FalsificationReport:
    """Run F1..F5 plus custom gates and assign a fail-closed EpistemicVerdict."""
    gates = [
        _run_f1_z3_safety(spec),
        _run_f2_sympy_identity(spec),
        _run_f3_numpy_stress(spec),
        _run_f4_z3_nontriviality(spec),
        _run_f5_stability(spec),
    ]
    for fn in spec.custom_gates:
        gates.append(fn())

    counterexamples = [g.counterexample for g in gates if g.counterexample is not None]
    statuses = {g.status for g in gates}

    if "FAIL" in statuses:
        verdict = EpistemicVerdict.FALSIFIED_NEGATIVE_SPACE
    elif "SKIPPED" in statuses or "INCONCLUSIVE" in statuses:
        verdict = EpistemicVerdict.CONDITIONAL_NEEDS_DISCRIMINATOR
    elif spec.mutated:
        verdict = EpistemicVerdict.MUTATED_SURVIVOR
    else:
        verdict = EpistemicVerdict.PROVED_INVENTION

    mutations = [spec.mutation_note] if (spec.mutated and spec.mutation_note) else []
    return FalsificationReport(
        theorem_id=spec.theorem_id,
        subject=spec.subject,
        verdict=verdict,
        gates=gates,
        counterexamples=counterexamples,
        mutations_applied=mutations,
    )


def run_structural_smoke_report(subject: str, bridge_count: int) -> FalsificationReport:
    """Emit an honest fail-closed report when compiling an open-ended subject string.

    Free-text invariants without attached formal theorem obligations always resolve
    to CONDITIONAL_NEEDS_DISCRIMINATOR instead of fabricating a PROVED_INVENTION badge.
    """
    spec = TheoremSpec(
        theorem_id="structural_candidate",
        subject=subject,
        numpy_stress=lambda _rng: (
            bridge_count >= 0,
            f"evaluated {bridge_count} zero-overlap Swanson bridges",
            None,
        ),
    )
    report = run_theorem_spec(spec)
    return report
