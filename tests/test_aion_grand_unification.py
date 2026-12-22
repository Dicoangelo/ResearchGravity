"""Tests for the ResearchGravity discovery.aion Grand Unification package."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from discovery.aion import (
    AIONSharedCodecs,
    ContinuousHoloCode,
    EpistemicReaction,
    EpistemicReactionNetwork,
    GaugeGraph,
    baseline_naive_flat_averaging,
    build_real_arxiv_frame,
    build_toric_holocode,
    compute_catalyst_graph_metrics,
    cycle_landauer_bound,
    dirichlet_heat_flow,
    execute_frontier_blueprint,
    hamming_7_4_3_matrix,
    perelman_surgery,
    polar_orthogonal,
    random_reflection,
    random_so_rotation,
    run_aion_demo,
    run_aion_prove,
    simulate_single_trial,
)


def test_no_hardcoded_machine_paths_or_sys_path_hacks() -> None:
    forbidden_user_prefix = "/" + "Users" + "/"
    forbidden_dashes = ("\u2013", "\u2014")
    pkg_dir = Path(__file__).resolve().parents[1] / "discovery" / "aion"
    files = sorted(pkg_dir.glob("*.py")) + [Path(__file__).resolve()]
    assert len(files) >= 10
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert forbidden_user_prefix not in text, f"hardcoded path in {path.name}"
        for dash in forbidden_dashes:
            assert dash not in text, f"em/en dash in {path.name}"
        if path.parent == pkg_dir:
            assert "sys.path.insert" not in text, f"sys.path hack in {path.name}"


def test_all_four_proof_suites_121_of_121() -> None:
    pytest.importorskip("z3")
    pytest.importorskip("sympy")

    result = run_aion_prove()
    assert result["all_passed"] is True
    assert result["totals"] == {
        "total_checks": 121,
        "total_passed": 121,
        "z3_passed": 89,
        "z3_total": 89,
        "sympy_passed": 32,
        "sympy_total": 32,
    }
    assert result["suites"]["thermo_gauge"]["total_passed"] == 31
    assert result["suites"]["holocode"]["total_passed"] == 45
    assert result["suites"]["autogenesis"]["total_passed"] == 22
    assert result["suites"]["aion_coupled"]["total_passed"] == 23


def test_pg01_invalid_and_non_orthogonal_matrices_fail_closed() -> None:
    eye2 = np.eye(2, dtype=np.float64)
    bad_cases = [
        2.0 * eye2,
        np.diag([1.0, 1e8]),
        np.zeros((2, 2), dtype=np.float64),
        np.array([[np.nan, 0.0], [0.0, 1.0]]),
        np.array([[np.inf, 0.0], [0.0, 1.0]]),
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            GaugeGraph(3, 2, [(0, 1), (1, 2), (2, 0)], [1.0, 1.0, 1.0], [eye2, eye2, bad])
    for non_finite in (bad_cases[3], bad_cases[4]):
        with pytest.raises(ValueError):
            polar_orthogonal(non_finite)
    valid = GaugeGraph(2, 2, [(0, 1)], [1.0], [eye2])
    with pytest.raises(ValueError):
        dirichlet_heat_flow(valid, np.array([[np.nan, 0.0], [0.0, 1.0]]))


def test_pg02_degenerate_topologies_and_weights() -> None:
    eye2 = np.eye(2, dtype=np.float64)
    with pytest.raises(ValueError):
        GaugeGraph(0, 2, [], [], [])
    with pytest.raises(ValueError):
        GaugeGraph(2, 2, [(0, 0)], [1.0], [eye2])
    with pytest.raises(ValueError):
        GaugeGraph(2, 2, [(0, 1)], [0.0], [eye2])
    with pytest.raises(ValueError):
        GaugeGraph(2, 2, [(0, 1)], [-2.0], [eye2])
    with pytest.raises(ValueError):
        GaugeGraph(2, 2, [(0, 1), (1, 0)], [1.0], [eye2, eye2])

    rng = np.random.default_rng(11)
    # Disconnected graph: frustrated triangle + isolated component
    g_disc = GaugeGraph(
        n_nodes=5,
        d=3,
        edges=[(0, 1), (1, 2), (2, 0), (3, 4)],
        weights=[1.0, 1.0, 1.0, 1.0],
        transports=[eye := np.eye(3), eye, random_reflection(rng, 3, rank=1), eye],
    )
    res_disc = perelman_surgery(g_disc, compute_ollivier=True)
    assert res_disc["is_connected"] is False
    assert res_disc["post_max_phi"] <= 1e-12
    assert res_disc["max_recovery_error"] <= 1e-12
    assert np.all(np.isfinite(res_disc["forman_ricci"]))
    assert np.all(np.isfinite(res_disc["ollivier_ricci"]))

    # Parallel multi-edges between same endpoints
    g_multi = GaugeGraph(
        n_nodes=2,
        d=3,
        edges=[(0, 1), (0, 1), (0, 1)],
        weights=[1.0, 1.0, 1.0],
        transports=[eye, random_so_rotation(rng, 3, 0.9), random_reflection(rng, 3, rank=1)],
    )
    res_multi = perelman_surgery(g_multi)
    assert res_multi["post_max_phi"] <= 1e-12
    assert res_multi["max_recovery_error"] <= 1e-12


def test_pg03_antipodal_full_rank_lift_and_no_cap_collision() -> None:
    eye4 = np.eye(4, dtype=np.float64)
    g_anti = GaugeGraph(
        n_nodes=3,
        d=4,
        edges=[(0, 1), (1, 2), (2, 0)],
        weights=[1.0, 1.0, 1.0],
        transports=[eye4, eye4, -eye4],
    )
    res = perelman_surgery(g_anti)
    assert res["k_lift"] == 4
    assert res["post_max_phi"] <= 1e-12
    assert res["max_recovery_error"] <= 1e-12
    assert res["orthogonality_error"] <= 1e-12

    # Two chords differing by 1e-7 must allocate distinct cap nodes at tol=1e-9
    eye2 = np.eye(2, dtype=np.float64)
    ang = 1e-7
    r_small = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    g_col = GaugeGraph(
        n_nodes=2,
        d=2,
        edges=[(0, 1), (0, 1), (0, 1)],
        weights=[10.0, 1.0, 1.0],
        transports=[eye2, r_small, eye2 @ np.array([[0.0, -1.0], [1.0, 0.0]])],
    )
    r_fine = np.array([[math.cos(2 * ang), -math.sin(2 * ang)], [math.sin(2 * ang), math.cos(2 * ang)]])
    g_col2 = GaugeGraph(
        n_nodes=2,
        d=2,
        edges=[(0, 1), (0, 1), (0, 1)],
        weights=[10.0, 1.0, 1.0],
        transports=[eye2, r_small, r_fine],
    )
    res_col = perelman_surgery(g_col2, tol=1e-9)
    assert res_col["n_cap_nodes"] == 2
    assert res_col["post_max_phi"] <= 1e-12
    assert res_col["max_recovery_error"] <= 1e-12
    _ = res_col, g_col


def test_pg06_holonomy_landauer_bound_and_disjoint_packing() -> None:
    rng = np.random.default_rng(77)
    u_cyc = random_so_rotation(rng, 4, angle=1.4, rank_pairs=1)
    with pytest.raises(ValueError):
        cycle_landauer_bound(u_cyc, [1.0, 1.0, 1.0], beta=-1.0)

    # Single-cycle actual flattening bits >= Theorem 1 lower bound
    g3 = GaugeGraph(
        n_nodes=3,
        d=4,
        edges=[(0, 1), (1, 2), (2, 0)],
        weights=[0.5, 2.0, 5.0],
        transports=[np.eye(4), np.eye(4), u_cyc],
    )
    lb = cycle_landauer_bound(u_cyc, g3.weights, beta=1.0)
    flat = baseline_naive_flat_averaging(g3)
    assert flat["bits_erased"] + 1e-12 >= lb["bits_erased_min"]

    # Overlapping multi-cycle graph: disjoint packing LB must never exceed actual flattening erasure
    g4 = GaugeGraph(
        n_nodes=4,
        d=4,
        edges=[(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)],
        weights=[1.0, 1.5, 0.8, 2.0, 1.2, 0.9],
        transports=[random_so_rotation(rng, 4, angle=1.1, rank_pairs=2) for _ in range(6)],
    )
    surg = perelman_surgery(g4)
    flat4 = baseline_naive_flat_averaging(g4)
    assert surg["landauer_bits_avoided_lower_bound"] <= flat4["bits_erased"] + 1e-12


def test_hc02_erased_index_validation_and_above_threshold_no_hallucination() -> None:
    tc = build_toric_holocode(5, interleaver="fibonacci")
    rng = np.random.default_rng(123)
    msg = rng.integers(0, 2, size=tc.k, dtype=np.uint8)
    cw = tc.encode(msg, rng=rng)

    # Duplicate erased indices are deduplicated cleanly
    ok, dec = tc.decode(cw, np.array([1, 1, 2, 2, 3], dtype=np.int64))
    assert ok is True and dec is not None and np.array_equal(dec, msg)

    for bad in (np.array([-1], dtype=np.int64), np.array([tc.n], dtype=np.int64)):
        with pytest.raises(ValueError):
            tc.decode(cw, bad)
        with pytest.raises(ValueError):
            tc.decode_peeling(cw, bad)

    # Above threshold (p=0.70): zero silent wrong-codeword hallucinations
    for _ in range(40):
        erased = np.flatnonzero(rng.random(tc.n) < 0.70).astype(np.int64)
        for fn in (tc.decode, tc.decode_peeling):
            dec_ok, dec_msg = fn(cw, erased)
            if dec_ok:
                assert dec_msg is not None and np.array_equal(dec_msg, msg)


def test_hc03_continuous_holocode_nan_rejection_and_erased_slot_isolation() -> None:
    h7 = hamming_7_4_3_matrix().astype(np.float64)
    cont = ContinuousHoloCode(h7, h7, interleaver="fibonacci")
    rng = np.random.default_rng(9)
    u_mat = rng.standard_normal((cont.k, 4))

    u_nan = u_mat.copy()
    u_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        cont.encode(u_nan)

    x_clean = cont.encode(u_mat)
    erased = np.arange(0, 12, dtype=np.int64)
    u_clean_hat, eff_rank, cond = cont.decode(x_clean, erased)
    assert eff_rank == cont.k and math.isfinite(cond)

    x_poison_erased = x_clean.copy()
    x_poison_erased[erased] = np.nan
    u_poison_hat, _, _ = cont.decode(x_poison_erased, erased)
    assert float(np.max(np.abs(u_clean_hat - u_poison_hat))) == 0.0

    x_poison_surv = x_clean.copy()
    x_poison_surv[20, 0] = np.nan
    with pytest.raises(ValueError):
        cont.decode(x_poison_surv, erased)


def test_hc05_chain_complex_exact_and_empty_erasure_syndrome_check() -> None:
    tc = build_toric_holocode(5, interleaver="fibonacci")
    checks = tc.verify_complex()
    assert all(checks.values())

    rng = np.random.default_rng(21)
    msg = rng.integers(0, 2, size=tc.k, dtype=np.uint8)
    cw = tc.encode(msg, rng=rng)
    flipped = cw.copy()
    flipped[0] ^= 1
    empty = np.zeros((0,), dtype=np.int64)
    assert tc.decode(flipped, empty) == (False, None)
    assert tc.decode_peeling(flipped, empty) == (False, None)


def test_ag02_lawvere_exteriority_blocks_self_and_cyclic_tautology() -> None:
    # Direct self-catalysis & same-silo catalyst must both be pruned
    ern_self = EpistemicReactionNetwork(
        n_species=3,
        home_silo=[0, 0, 1],
        food_set={0, 1, 2},
        reactions=[
            EpistemicReaction(rid=0, u=0, v=1, catalysts=(0,), exterior_catalysts=(0,)),
            EpistemicReaction(rid=1, u=0, v=1, catalysts=(1,), exterior_catalysts=(1,)),
        ],
    )
    assert ern_self.max_eraf(require_exterior=True)[0] == set()

    # 2-hop mutual product cycle between overlapping silos must be pruned in RAF and CAF
    ern_cyc = EpistemicReactionNetwork(
        n_species=3,
        home_silo=[0, 1, 2],
        food_set={0, 1, 2},
        reactions=[
            EpistemicReaction(rid=0, u=0, v=1, catalysts=(4,), exterior_catalysts=(4,)),
            EpistemicReaction(rid=1, u=1, v=2, catalysts=(3,), exterior_catalysts=(3,)),
        ],
    )
    assert ern_cyc.max_eraf(require_exterior=True, require_caf=False)[0] == set()
    assert ern_cyc.max_eraf(require_exterior=True, require_caf=True)[0] == set()

    # High-level scoring must assign 0.0 when only same-silo catalysts exist
    single = np.array([50, 50, 50], dtype=np.int64)
    pair = np.array([[0, 0, 10], [0, 0, 10], [10, 10, 0]], dtype=np.int64)
    disc_same = np.array([[10, 0, 0], [10, 0, 0], [10, 0, 0]], dtype=np.float64)
    out_same = compute_catalyst_graph_metrics(single, pair, disc_same, total_docs=1000)
    rec01 = next(r for r in out_same["pair_records"] if (r["u"], r["v"]) == (0, 1))
    assert rec01["n_ext_catalysts"] == 0
    assert rec01["scores"]["autogenesis_eraf"] == 0.0


def test_ag03_feinberg_deficiency_validation_canonicalization_and_exact_rank() -> None:
    ern = EpistemicReactionNetwork(n_species=4, home_silo=[0, 1, 2, 0], food_set={0, 1, 2}, reactions=[])
    assert ern.feinberg_deficiency([])["delta"] == 0
    assert ern.feinberg_deficiency([(((0, 1),), ((0, 1),))])["delta"] == 0

    with pytest.raises(ValueError):
        ern.feinberg_deficiency([(((0, -1),), ((1, 1),))])
    with pytest.raises(ValueError):
        ern.feinberg_deficiency([(((0, 0),), ((1, 1),))])

    # Duplicate species canonicalization: (0,1)+(0,1) == (0,2)
    dup = ern.feinberg_deficiency([(((0, 1), (0, 1)), ((1, 1),))])
    canon = ern.feinberg_deficiency([(((0, 2),), ((1, 1),))])
    assert dup == canon == {"n_complexes": 2, "linkage_classes": 1, "stoich_rank": 1, "delta": 0}

    # Exact SymPy rank on huge coefficients (1e16 + 1)
    big = 10**16
    huge = ern.feinberg_deficiency(
        [
            (((0, big),), ((1, big),)),
            (((0, big + 1),), ((1, big),)),
        ]
    )
    assert huge["stoich_rank"] == 2
    assert huge["delta"] == 0

    # With base synthesis u+v->uv + 3 exterior enzyme pathways => delta == 3
    with_base = [(((0, 1), (1, 1)), ((3, 1),))] + [
        (((0, 1), (1, 1), (c, 1)), ((3, 1), (c, 1))) for c in (4, 5, 6)
    ]
    assert ern.feinberg_deficiency(with_base)["delta"] == 3


def test_ai04_aion_engine_fail_closed_input_validation() -> None:
    codecs = AIONSharedCodecs(toric_L=5, interleaver="fibonacci")
    rng = np.random.default_rng(5)
    for kwargs in (
        {"lambda_ext": float("nan")},
        {"lambda_ext": -1.0},
        {"compaction_p": 1.2},
        {"compaction_p": float("nan")},
        {"phi_angle": float("inf")},
        {"h0_nats": 0.0},
        {"n_generations": 0},
        {"d0": 1},
        {"active_cap": 0},
        {"erasure_mode": "bogus_mode"},
    ):
        with pytest.raises(ValueError):
            simulate_single_trial("full_aion", codecs, rng, **kwargs)

    ppmi = np.zeros((4, 4), dtype=np.float64)
    disc = np.eye(4, dtype=np.float64)
    ppmi_nan = ppmi.copy()
    ppmi_nan[0, 1] = np.nan
    with pytest.raises(ValueError):
        build_real_arxiv_frame(ppmi_nan, disc, node_id=0, d=2)
    with pytest.raises(ValueError):
        build_real_arxiv_frame(ppmi, disc, node_id=0, d=0)
    with pytest.raises(ValueError):
        build_real_arxiv_frame(ppmi, disc, node_id=99, d=2)

    rx_ok = {
        "rank": 1,
        "u_id": 0,
        "v_id": 1,
        "u_slug": "u",
        "v_slug": "v",
        "u_home_silo": "s0",
        "v_home_silo": "s1",
        "silo_js_divergence": 0.5,
        "n_exterior_catalysts": 1,
        "exact_delta_ep_lift": 1,
        "downstream_cascade_potential": 0,
        "autogenesis_score": 1.0,
        "lawvere_exteriority_verified": True,
        "primary_catalyst": {
            "catalyst_id": 2,
            "catalyst_slug": "c",
            "catalyst_name": "cat",
            "catalyst_home_silo": "s2",
            "pmi_uc": 1.0,
            "pmi_vc": 1.0,
        },
    }
    for bad_wipe in (float("nan"), -0.5, 1.5):
        with pytest.raises(ValueError):
            execute_frontier_blueprint(rx_ok, ppmi, disc, codecs, wipe_fraction=bad_wipe)
    rx_bad_js = dict(rx_ok, silo_js_divergence=float("nan"))
    with pytest.raises(ValueError):
        execute_frontier_blueprint(rx_bad_js, ppmi, disc, codecs)
    rx_bad_pmi = dict(rx_ok, primary_catalyst=dict(rx_ok["primary_catalyst"], pmi_vc=float("nan")))
    with pytest.raises(ValueError):
        execute_frontier_blueprint(rx_bad_pmi, ppmi, disc, codecs)


def test_coupled_aion_demo_survival_and_zero_erasure() -> None:
    t0 = time.perf_counter()
    summary = run_aion_demo(n_trials=10, n_generations=8, compaction_p=0.35, seed=20261222)
    elapsed = time.perf_counter() - t0
    arms = summary["arms"]
    assert set(arms) == {"naive_llm", "no_autogenesis", "no_perelman", "no_holocode", "full_aion"}
    assert arms["full_aion"]["survival_rate"] > arms["naive_llm"]["survival_rate"]
    assert arms["full_aion"]["survival_rate"] > arms["no_autogenesis"]["survival_rate"]
    assert arms["full_aion"]["mean_cum_bits_erased"] == 0.0
    assert arms["full_aion"]["max_post_surgery_phi"] <= 1e-12
    assert arms["full_aion"]["mean_final_concept_dim"] > 6.0
    assert elapsed < 15.0


def test_cli_aion_prove_and_aion_demo() -> None:
    pytest.importorskip("z3")
    pytest.importorskip("sympy")

    proc_prove = subprocess.run(
        [sys.executable, "-m", "discovery", "aion-prove"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_prove.returncode == 0, proc_prove.stderr
    prove_payload = json.loads(proc_prove.stdout)
    assert prove_payload["all_passed"] is True
    assert prove_payload["totals"]["total_passed"] == 121
    assert prove_payload["totals"]["total_checks"] == 121

    proc_demo = subprocess.run(
        [sys.executable, "-m", "discovery", "aion-demo"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_demo.returncode == 0, proc_demo.stderr
    demo_payload = json.loads(proc_demo.stdout)
    assert demo_payload["arms"]["full_aion"]["mean_cum_bits_erased"] == 0.0
    assert demo_payload["arms"]["full_aion"]["max_post_surgery_phi"] <= 1e-12
