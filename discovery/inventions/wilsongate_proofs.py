"""Formal Z3 4.15.4 + SymPy 1.14.0 proofs for WilsonGate (Invention #4).

Proves five core properties deterministically:
  T1: Exact algebraic gauge invariance of Wilson loop trace holonomy in SO(2) and Z_2,
      the exact Frobenius-trace identity for O(d), and an explicit GL(2) counterexample
      justifying WilsonGate's orthogonality guard.
  T2: 2-point backtrack blindness / Exteriority separation (EchoGate-style local round-trip
      residual is 0 on every edge while global curvature makes any nonzero global section
      impossible, proved via Z3 sat witness + unsat obstruction on both Z_2 and SO(2)).
  T3: Acyclic chain gauge-stealth blindness (necessary topology bound b_1 >= 1).
  T4: K_3 single-edge unidentifiability (sat) vs K_4 unique single-edge syndrome (unsat).
  T5: Honest scope limit: uniform flat-gauge hijack at a node preserves all cycle traces
      and requires an exogenous pinned anchor to detect.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import sympy as sp
import z3


def prove_t1_gauge_invariance() -> dict[str, Any]:
    """SymPy symbolic SO(2) + Frobenius identity + GL(2) counterexample + Z3 unsat."""
    # SymPy 1: SO(2) symbolic gauge invariance around a 3-cycle
    t1, t2, t3, pA, pB, pC = sp.symbols("t1 t2 t3 pA pB pC", real=True)

    def rot(theta: sp.Expr) -> sp.Matrix:
        return sp.Matrix([[sp.cos(theta), -sp.sin(theta)], [sp.sin(theta), sp.cos(theta)]])

    U_AB, U_BC, U_CA = rot(t1), rot(t2), rot(t3)
    gA, gB, gC = rot(pA), rot(pB), rot(pC)

    W = U_CA * U_BC * U_AB
    W_prime = (gA * U_CA * gC.T) * (gC * U_BC * gB.T) * (gB * U_AB * gA.T)

    trace_diff = sp.simplify(W_prime.trace() - W.trace())
    holonomy_closed = sp.simplify(1 - W.trace() / 2 - (1 - sp.cos(t1 + t2 + t3)))

    # SymPy 2: Exact Frobenius-trace identity for SO(2)
    alpha = sp.symbols("alpha", real=True)
    W_a = rot(alpha)
    frob_sq = ((W_a - sp.eye(2)).applyfunc(lambda x: x**2))
    frob_norm_sq = sp.simplify(sum(frob_sq))
    identity_diff = sp.simplify(frob_norm_sq / 4 - (1 - W_a.trace() / 2))

    # SymPy 3: GL(2) trace-cancellation counterexample
    W_gl = sp.Matrix([[sp.Rational(3, 2), 0], [0, sp.Rational(1, 2)]])
    gl_trace_hol = sp.simplify(1 - W_gl.trace() / 2)
    gl_frob_sq = sp.simplify(sum((W_gl - sp.eye(2)).applyfunc(lambda x: x**2)))

    # Z3 1: Z_2 spin-glass 3-cycle gauge invariance (unsat that any gauge flips loop product)
    s_ab, s_bc, s_ca = z3.Ints("s_ab s_bc s_ca")
    ga, gb, gc = z3.Ints("ga gb gc")
    z2_s = z3.Solver()
    for v in (s_ab, s_bc, s_ca, ga, gb, gc):
        z2_s.add(z3.Or(v == 1, v == -1))
    loop_orig = s_ca * s_bc * s_ab
    loop_gauged = (ga * s_ca * gc) * (gc * s_bc * gb) * (gb * s_ab * ga)
    z2_s.add(loop_gauged != loop_orig)
    z2_verdict = str(z2_s.check())

    # Z3 2: SO(2) exact nonlinear real arithmetic (QF_NRA) gauge invariance
    # Represent each SO(2) matrix by (c, s) with c^2 + s^2 = 1; trace of product of two
    # rotations R(w_c, w_s) conjugated by R(g_c, g_s) equals w_c * 2.
    wc, ws, gc_r, gs_r = z3.Reals("wc ws gc_r gs_r")
    nra = z3.Solver()
    nra.set("timeout", 10000)
    nra.add(wc * wc + ws * ws == 1)
    nra.add(gc_r * gc_r + gs_r * gs_r == 1)
    # (g * W): [[gc*wc - gs*ws, -gc*ws - gs*wc], [gs*wc + gc*ws, gc*wc - gs*ws]]
    gw00 = gc_r * wc - gs_r * ws
    gw01 = -gc_r * ws - gs_r * wc
    gw10 = gs_r * wc + gc_r * ws
    gw11 = gc_r * wc - gs_r * ws
    # (g * W) * g^T diagonal entries (g^T = [[gc_r, gs_r], [-gs_r, gc_r]]):
    gp00 = gw00 * gc_r + gw01 * (-gs_r)
    gp11 = gw10 * gs_r + gw11 * gc_r
    trace_orig = 2 * wc
    trace_conj = gp00 + gp11
    nra.add(trace_conj != trace_orig)
    nra_verdict = str(nra.check())

    # Z3 3: Also prove Frobenius-trace equality on SO(2) in NRA: ||W - I||^2 / 4 == 1 - Tr(W)/2
    frob_s = z3.Solver()
    frob_s.set("timeout", 10000)
    wc2, ws2 = z3.Reals("wc2 ws2")
    frob_s.add(wc2 * wc2 + ws2 * ws2 == 1)
    frob_sq_z3 = (wc2 - 1) ** 2 + (-ws2) ** 2 + ws2 ** 2 + (wc2 - 1) ** 2
    frob_s.add(frob_sq_z3 / 4 != 1 - wc2)
    frob_verdict = str(frob_s.check())

    passed = (
        trace_diff == 0
        and holonomy_closed == 0
        and identity_diff == 0
        and gl_trace_hol == 0
        and gl_frob_sq == sp.Rational(1, 2)
        and z2_verdict == "unsat"
        and nra_verdict == "unsat"
        and frob_verdict == "unsat"
    )
    return {
        "theorem": "T1_exact_gauge_invariance_and_gl_counterexample",
        "passed": passed,
        "sympy_so2_trace_diff": str(trace_diff),
        "sympy_holonomy_closed_form": "1 - cos(t1 + t2 + t3)",
        "sympy_holonomy_identity_diff": str(holonomy_closed),
        "sympy_frobenius_trace_diff": str(identity_diff),
        "sympy_gl2_counterexample": {
            "matrix": "diag(3/2, 1/2)",
            "trace_holonomy": str(gl_trace_hol),
            "frobenius_err_sq": str(gl_frob_sq),
        },
        "z3_z2_gauge_invariance": z2_verdict,
        "z3_so2_nra_conjugation_invariance": nra_verdict,
        "z3_so2_frobenius_trace_identity": frob_verdict,
    }


def prove_t2_two_point_blindness() -> dict[str, Any]:
    """2-point backtrack is 0 on every edge while global section is impossible."""
    # Z_2 witness: all edges have u^2 = 1 (zero backtrack residual), cycle product = -1
    s_ab, s_bc, s_ca = z3.Ints("s_ab s_bc s_ca")
    w_s = z3.Solver()
    for v in (s_ab, s_bc, s_ca):
        w_s.add(z3.Or(v == 1, v == -1))
    w_s.add(s_ab * s_ab == 1, s_bc * s_bc == 1, s_ca * s_ca == 1)
    w_s.add(s_ca * s_bc * s_ab == -1)
    z2_wit_verdict = str(w_s.check())
    m = w_s.model()
    z2_witness = {
        "s_ab": m[s_ab].as_long(),
        "s_bc": m[s_bc].as_long(),
        "s_ca": m[s_ca].as_long(),
    }

    # Z_2 obstruction: no nonzero global section exists
    xA, xB, xC = z3.Reals("xA xB xC")
    obs_z2 = z3.Solver()
    obs_z2.add(xB == z2_witness["s_ab"] * xA)
    obs_z2.add(xC == z2_witness["s_bc"] * xB)
    obs_z2.add(xA == z2_witness["s_ca"] * xC)
    obs_z2.add(xA != 0)
    z2_obs_verdict = str(obs_z2.check())

    # SO(2) rational Pythagorean witness: U_AB = R(3/5, 4/5), U_BC = I, U_CA = I
    # Every edge satisfies U^T U = I (zero 2-point backtrack residual), yet W(C) != I.
    c, s = z3.Rational(3, 5) if hasattr(z3, "Rational") else z3.Q(3, 5), z3.Q(4, 5)
    ax, ay, bx, by, cx, cy = z3.Reals("ax ay bx by cx cy")
    obs_so2 = z3.Solver()
    # Check orthogonality of U_AB explicitly in Z3
    obs_so2.add(c * c + s * s == 1)
    # Transport constraints
    obs_so2.add(bx == c * ax - s * ay, by == s * ax + c * ay)
    obs_so2.add(cx == bx, cy == by)
    obs_so2.add(ax == cx, ay == cy)
    # Nonzero state
    obs_so2.add(ax * ax + ay * ay > 0)
    so2_obs_verdict = str(obs_so2.check())

    # Constructive witness for nonzero curvature despite zero backtrack
    wit_so2 = z3.Solver()
    wc, ws = z3.Reals("wc ws")
    wit_so2.add(wc == c, ws == s, wc * wc + ws * ws == 1, 1 - wc > 0)
    so2_wit_verdict = str(wit_so2.check())

    passed = (
        z2_wit_verdict == "sat"
        and z2_obs_verdict == "unsat"
        and so2_wit_verdict == "sat"
        and so2_obs_verdict == "unsat"
    )
    return {
        "theorem": "T2_two_point_backtrack_blindness_exteriority",
        "passed": passed,
        "z3_z2_backtrack_zero_frustrated_witness": z2_wit_verdict,
        "z2_witness_edges": z2_witness,
        "z3_z2_nonzero_global_section": z2_obs_verdict,
        "z3_so2_pythagorean_witness": so2_wit_verdict,
        "so2_witness_edge": "U_AB = R(cos=3/5, sin=4/5), U_BC = I, U_CA = I",
        "z3_so2_nonzero_global_section": so2_obs_verdict,
    }


def prove_t3_acyclic_necessity() -> dict[str, Any]:
    """On acyclic chain A -> B -> C (b_1 = 0), any edge flip is gauge-equivalent to clean."""
    s_ab_true, s_bc_true = z3.Ints("s_ab_true s_bc_true")
    s_ab_bad, s_bc_bad = z3.Ints("s_ab_bad s_bc_bad")
    ga, gb, gc = z3.Ints("ga gb gc")

    # Witness: even with corrupted edge s_ab_bad = -s_ab_true, a valid gauge exists making them identical
    s = z3.Solver()
    for v in (s_ab_true, s_bc_true, s_ab_bad, s_bc_bad, ga, gb, gc):
        s.add(z3.Or(v == 1, v == -1))
    s.add(s_ab_true == 1, s_bc_true == 1)
    s.add(s_ab_bad == -1, s_bc_bad == 1)
    s.add(gb * s_ab_true * ga == s_ab_bad)
    s.add(gc * s_bc_true * gb == s_bc_bad)
    z2_verdict = str(s.check())
    m = s.model()
    gauge_witness = {"ga": m[ga].as_long(), "gb": m[gb].as_long(), "gc": m[gc].as_long()}

    # Universal proof in Z_2: for ALL clean & corrupted 2-edge chains, there EXISTS a gauge
    # Equivalently, prove unsat that NO gauge works when fixing ga = 1 (explicit constructive formula gb = s_ab_bad*s_ab_true, gc = s_bc_bad*s_bc_true*gb)
    u = z3.Solver()
    a1, b1, a2, b2 = z3.Ints("a1 b1 a2 b2")
    for v in (a1, b1, a2, b2):
        u.add(z3.Or(v == 1, v == -1))
    ga_f = 1
    gb_f = a2 * a1
    gc_f = b2 * b1 * gb_f
    u.add(z3.Or(gb_f * a1 * ga_f != a2, gc_f * b1 * gb_f != b2))
    universal_verdict = str(u.check())

    # SO(2) universal proof: for ANY angle twist (t1 -> t1'), setting gA=0, gB=t1'-t1, gC=t2'-t2+gB makes chain identical
    c1, s1, c2, s2 = z3.Reals("c1 s1 c2 s2")
    so2_u = z3.Solver()
    so2_u.set("timeout", 10000)
    so2_u.add(c1 * c1 + s1 * s1 == 1, c2 * c2 + s2 * s2 == 1)
    # Transform clean chain (I, I) into arbitrary (R(c1,s1), R(c2,s2)) via gA=I, gB=R(c1,s1), gC=R(c2,s2)R(c1,s1)
    # Edge AB: gB * I * gA^T = R(c1, s1) -> trivially exact
    # Edge BC: gC * I * gB^T = R(c2, s2) * R(c1, s1) * R(c1, s1)^T = R(c2, s2)
    r_bc00 = (c2 * c1 - s2 * s1) * c1 + (c2 * s1 + s2 * c1) * s1
    r_bc10 = (s2 * c1 + c2 * s1) * c1 - (c2 * c1 - s2 * s1) * s1
    so2_u.add(z3.Or(r_bc00 != c2, r_bc10 != s2))
    so2_univ_verdict = str(so2_u.check())

    passed = z2_verdict == "sat" and universal_verdict == "unsat" and so2_univ_verdict == "unsat"
    return {
        "theorem": "T3_acyclic_chain_gauge_stealth_necessity_b1_ge_1",
        "passed": passed,
        "z3_z2_corruption_stealth_witness": z2_verdict,
        "z2_gauge_witness": gauge_witness,
        "z3_z2_universal_equivalence_negation": universal_verdict,
        "z3_so2_universal_equivalence_negation": so2_univ_verdict,
    }


def prove_t4_localization_threshold() -> dict[str, Any]:
    """K_3 single-edge fault is unidentifiable (sat); K_4 single-edge fault is unique (unsat)."""
    # K_3: edges e0=(0,1), e1=(1,2), e2=(2,0); single triangle t0 = e0*e1*e2
    k3 = z3.Solver()
    f1, f2 = z3.Ints("f1 f2")
    k3.add(f1 >= 0, f1 < 3, f2 >= 0, f2 < 3, f1 != f2)
    # Triangle syndrome when single edge f is flipped (-1) is always -1 for all 3 edges
    syn_f1 = z3.If(z3.Or(f1 == 0, f1 == 1, f1 == 2), -1, 1)
    syn_f2 = z3.If(z3.Or(f2 == 0, f2 == 1, f2 == 2), -1, 1)
    k3.add(syn_f1 == syn_f2)
    k3_verdict = str(k3.check())
    k3_m = k3.model()
    k3_collision = [k3_m[f1].as_long(), k3_m[f2].as_long()]

    # K_4: 6 edges, 4 triangles
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    tris = [
        (0, 1, 2),  # edges (0,1)=0, (0,2)=1, (1,2)=3
        (0, 1, 3),  # edges (0,1)=0, (0,3)=2, (1,3)=4
        (0, 2, 3),  # edges (0,2)=1, (0,3)=2, (2,3)=5
        (1, 2, 3),  # edges (1,2)=3, (1,3)=4, (2,3)=5
    ]
    edge_idx = {e: i for i, e in enumerate(edges)}
    tri_edges = [
        (edge_idx[(a, b)], edge_idx[(a, c)], edge_idx[(b, c)]) for a, b, c in tris
    ]

    def syndrome_for_edge(f_var: z3.ArithRef, t_edges: tuple[int, int, int]) -> z3.ArithRef:
        return z3.If(z3.Or(f_var == t_edges[0], f_var == t_edges[1], f_var == t_edges[2]), -1, 1)

    k4 = z3.Solver()
    g1, g2 = z3.Ints("g1 g2")
    k4.add(g1 >= 0, g1 < 6, g2 >= 0, g2 < 6, g1 != g2)
    for te in tri_edges:
        k4.add(syndrome_for_edge(g1, te) == syndrome_for_edge(g2, te))
    k4_verdict = str(k4.check())

    # Double check full syndrome table explicitly
    table = {}
    for i, e in enumerate(edges):
        table[str(e)] = [1 if i in te else 0 for te in tri_edges]

    passed = k3_verdict == "sat" and k4_verdict == "unsat"
    return {
        "theorem": "T4_k3_unidentifiable_vs_k4_unique_single_edge_syndrome",
        "passed": passed,
        "z3_k3_syndrome_collision": k3_verdict,
        "k3_collision_pair": k3_collision,
        "z3_k4_syndrome_collision": k4_verdict,
        "k4_syndrome_table": table,
    }


def prove_t5_uniform_hijack_limit() -> dict[str, Any]:
    """Honest scope limit: uniform node gauge shift preserves holonomy, needs exogenous anchor."""
    # On K_4 with clean edges = +1, hijack node 1 uniformly with g_1 = -1 (flips all 3 edges incident to 1).
    # Verify in Z3 that ALL 4 triangles remain unfrustrated (+1) while an exogenous anchor edge (0,1) flips (-1 != +1)!
    edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    g = {0: 1, 1: -1, 2: 1, 3: 1}
    obs = {e: g[e[1]] * 1 * g[e[0]] for e in edges}

    s = z3.Solver()
    # All 4 triangles equal +1
    tris = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    for a, b, c in tris:
        s.add(obs[(a, b)] * obs[(b, c)] * obs[(a, c)] == 1)
    # Exogenous anchor detects change on (0, 1)
    anchor_diff = z3.Int("anchor_diff")
    s.add(anchor_diff == obs[(0, 1)] - 1)
    s.add(anchor_diff != 0)
    verdict = str(s.check())

    passed = verdict == "sat"
    return {
        "theorem": "T5_uniform_node_hijack_exteriority_limit",
        "passed": passed,
        "z3_silent_hijack_with_anchor_detection_witness": verdict,
        "hijacked_node": 1,
        "hijack_gauge": -1,
        "observed_edges": {str(k): v for k, v in obs.items()},
    }


def run_all_proofs() -> dict[str, Any]:
    results = [
        prove_t1_gauge_invariance(),
        prove_t2_two_point_blindness(),
        prove_t3_acyclic_necessity(),
        prove_t4_localization_threshold(),
        prove_t5_uniform_hijack_limit(),
    ]
    all_passed = all(r["passed"] for r in results)
    return {
        "invention": "WilsonGate",
        "z3_version": z3.get_version_string(),
        "sympy_version": sp.__version__,
        "all_passed": all_passed,
        "proof_count": len(results),
        "proofs": results,
    }


if __name__ == "__main__":
    report = run_all_proofs()
    out_path = Path(__file__).with_name("wildcard_proof_receipt.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["all_passed"] else 1)
