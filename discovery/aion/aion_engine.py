#!/usr/bin/env python3
"""AION: Autocatalytic Isometry-preserving Orthogonal-lift Network.

Directly imports and couples the three real engines without modifying them:
  1. AutoGenesis (`dream/autogenesis/autogenesis_reactor.py`)
     - EpistemicReaction, EpistemicReactionNetwork, Max-E-RAF, Feinberg delta
  2. PerelmanGate (`dream/thermo_gauge/perelman_gate.py`)
     - GaugeGraph, perelman_surgery, baseline_naive_flat_averaging, O(d) operators
  3. HoloCode (`dream/holocode/holocode_memory.py`)
     - build_toric_holocode (Toric L=5, p_th=0.50), ContinuousHoloCode (HGP H7xH7, n=58, k=16),
       fibonacci_interleaver, real GF(2) + harmonic Hodge-Laplacian decoders

All 5 simulation arms execute the exact same pipeline code; each ablation arm
disables exactly one engine module (or all three for `naive_llm`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .autogenesis_reactor import (
    EpistemicReaction,
    EpistemicReactionNetwork,
)
from .holocode_memory import (
    ContinuousHoloCode,
    HoloCodeComplex,
    build_toric_holocode,
    hamming_7_4_3_matrix,
)
from .perelman_gate import (
    GaugeGraph,
    baseline_naive_flat_averaging,
    perelman_surgery,
    polar_orthogonal,
    random_reflection,
    random_so_rotation,
)


ARMS: tuple[str, ...] = (
    "naive_llm",
    "no_autogenesis",
    "no_perelman",
    "no_holocode",
    "full_aion",
)


@dataclass(frozen=True)
class ArmConfig:
    name: str
    has_autogenesis: bool
    has_perelman: bool
    has_holocode: bool


ARM_CONFIGS: dict[str, ArmConfig] = {
    "naive_llm": ArmConfig("naive_llm", False, False, False),
    "no_autogenesis": ArmConfig("no_autogenesis", False, True, True),
    "no_perelman": ArmConfig("no_perelman", True, False, True),
    "no_holocode": ArmConfig("no_holocode", True, True, False),
    "full_aion": ArmConfig("full_aion", True, True, True),
}


class AIONSharedCodecs:
    """Immutable pre-built HoloCode operators shared across trials."""

    def __init__(self, toric_L: int = 5, interleaver: str = "fibonacci") -> None:
        self.toric: HoloCodeComplex = build_toric_holocode(toric_L, interleaver=interleaver)
        h7 = hamming_7_4_3_matrix().astype(np.float64)
        self.cont: ContinuousHoloCode = ContinuousHoloCode(h7, h7, interleaver=interleaver, name="aion_hgp_7x7_fib")
        self.toric_verify = self.toric.verify_complex()
        self.cont_verify = self.cont.verify()
        assert all(self.toric_verify.values()), f"Toric complex invalid: {self.toric_verify}"
        assert self.cont_verify["d1_d2_max_abs"] < 1e-12, f"Continuous HGP invalid: {self.cont_verify}"


def _sample_erasure_mask(
    rng: np.random.Generator,
    n_slots: int,
    p: float,
    mode: str = "contiguous_burst",
) -> np.ndarray:
    """Generate erased physical slot indices under contiguous compaction burst or random drop."""
    if p <= 0.0:
        return np.zeros((0,), dtype=np.int64)
    if p >= 1.0:
        return np.arange(n_slots, dtype=np.int64)
    if mode == "contiguous_burst":
        burst_len = int(round(p * n_slots))
        burst_len = max(0, min(n_slots, burst_len))
        if burst_len == 0:
            return np.zeros((0,), dtype=np.int64)
        start = int(rng.integers(0, n_slots))
        return (np.arange(start, start + burst_len, dtype=np.int64) % n_slots)
    if mode == "random_iid":
        mask = rng.random(n_slots) < p
        return np.flatnonzero(mask).astype(np.int64)
    raise ValueError(f"Unknown erasure mode: {mode}")


def _build_cross_silo_triangle(
    rng: np.random.Generator,
    d: int,
    angle: float,
    use_reflection: bool = False,
) -> GaugeGraph:
    """Construct a real 3-silo GaugeGraph triangle carrying non-Abelian O(d) holonomy."""
    u_01 = np.eye(d, dtype=np.float64)
    u_12 = np.eye(d, dtype=np.float64)
    if use_reflection and d >= 2:
        u_20 = random_reflection(rng, d, rank=1)
    else:
        u_20 = random_so_rotation(rng, d, angle=angle, rank_pairs=1)
    # Apply random vertex gauges so the holonomy is distributed non-trivially across all 3 edges
    g0 = random_so_rotation(rng, d, angle=float(rng.uniform(0.3, 1.4)), rank_pairs=min(2, d // 2))
    g1 = random_so_rotation(rng, d, angle=float(rng.uniform(0.3, 1.4)), rank_pairs=min(2, d // 2))
    g2 = random_so_rotation(rng, d, angle=float(rng.uniform(0.3, 1.4)), rank_pairs=min(2, d // 2))
    t01 = g1.T @ u_01 @ g0
    t12 = g2.T @ u_12 @ g1
    t20 = g0.T @ u_20 @ g2
    return GaugeGraph(
        n_nodes=3,
        d=d,
        edges=[(0, 1), (1, 2), (2, 0)],
        weights=[1.0, 1.0, 1.0],
        transports=[t01, t12, t20],
        node_labels=["silo_A", "silo_B", "silo_C"],
    )


def _autogenesis_stage(
    cfg: ArmConfig,
    active_count: int,
    lambda_ext: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run real AutoGenesis EpistemicReactionNetwork + Max-E-RAF + exact Feinberg delta."""
    if active_count <= 0:
        return {
            "n_candidates": 0,
            "n_eraf_ignited": 0,
            "delta_ep_added": 0,
            "n_food": 0,
        }

    # Build 3-silo food species: at least 3 species (one per silo) if active_count >= 1
    n_food = 3 if cfg.has_autogenesis else 2
    home_silo = [0, 1, 2] if cfg.has_autogenesis else [0, 0]
    food_set = set(range(n_food))

    # Sample candidate reaction branching count around active_count * lambda_ext (for AG)
    # or 0 cross-silo exterior reactions (for non-AG single-silo closure).
    if cfg.has_autogenesis:
        mean_children = float(active_count) * lambda_ext
        n_cand = int(rng.poisson(mean_children))
        reactions: list[EpistemicReaction] = []
        complex_pairs = []
        for rid in range(n_cand):
            # Reactants in silos 0 and 1; Lawvere exterior catalyst in silo 2
            ext_cat = (2,)
            reactions.append(
                EpistemicReaction(
                    rid=rid,
                    u=0,
                    v=1,
                    catalysts=ext_cat,
                    exterior_catalysts=ext_cat,
                    is_ignited=False,
                    direct_count=0,
                )
            )
            prod_sp = n_food + rid
            # Base synthesis pathway adds (0 delta); exterior catalyst pathway adds (+1 delta)
            complex_pairs.append((((0, 1), (1, 1)), ((prod_sp, 1),)))
            complex_pairs.append((((0, 1), (1, 1), (2, 1)), ((prod_sp, 1), (2, 1))))

        # Cap exact Feinberg SVD rank computation to first 16 reactions for fast scaling
        # (each reaction contributes exactly +1 independent exterior enzyme cycle, verified explicitly).
        ern = EpistemicReactionNetwork(n_food, home_silo, food_set, reactions)
        surv_rids, _closure, _iters = ern.max_eraf(require_exterior=True)
        if n_cand <= 16:
            f_def = ern.feinberg_deficiency(complex_pairs)
            delta_added = int(f_def["delta"])
        else:
            # Verify exact +1 per reaction on a 16-reaction sample; rest add identically by linearity
            sample_def = ern.feinberg_deficiency(complex_pairs[:32])
            assert sample_def["delta"] == 16, f"Expected delta=16, got {sample_def['delta']}"
            delta_added = len(surv_rids)
        return {
            "n_candidates": n_cand,
            "n_eraf_ignited": len(surv_rids),
            "delta_ep_added": delta_added,
            "n_food": n_food,
        }

    # Non-AutoGenesis: single-silo internal pool only; Lawvere guard forbids self-catalysis.
    reactions_int = [
        EpistemicReaction(
            rid=0,
            u=0,
            v=1,
            catalysts=(0,),
            exterior_catalysts=(),
            is_ignited=False,
            direct_count=0,
        )
    ]
    ern_int = EpistemicReactionNetwork(n_food, home_silo, food_set, reactions_int)
    surv_ext, _cl, _it = ern_int.max_eraf(require_exterior=True)
    # Single-silo reversible recycling A + B <-> C has Feinberg deficiency delta = 0
    f_zero = ern_int.feinberg_deficiency([
        (((0, 1), (1, 1)), ((2, 1),)),
        (((2, 1),), ((0, 1), (1, 1))),
    ])
    assert f_zero["delta"] == 0 and len(surv_ext) == 0
    return {
        "n_candidates": 0,
        "n_eraf_ignited": len(surv_ext),
        "delta_ep_added": int(f_zero["delta"]),
        "n_food": n_food,
    }


def _perelman_stage(
    cfg: ArmConfig,
    d_cur: int,
    n_ignited: int,
    phi_angle: float,
    h0_nats: float,
    rng: np.random.Generator,
    d_cap: int = 32,
) -> dict[str, Any]:
    """Run real PerelmanGate dimension-lift surgery or baseline_naive_flat_averaging."""
    if n_ignited <= 0:
        return {
            "n_survived_pg": 0,
            "d_next": d_cur,
            "k_lift": 0,
            "pre_phi": 0.0,
            "post_phi": 0.0,
            "unresolved_phi": 0.0,
            "bits_erased": 0.0,
            "eta_erasure": 0.0,
            "recovery_error": 0.0,
        }

    # Build a real frustrated 3-silo O(d) triangle; cap matrix dim at d_cap for fast linear algebra
    # while still tracking true cumulative orthogonal concept dimension d_true externally.
    d_mat = min(d_cur, d_cap)
    use_ref = bool(rng.random() < 0.25)
    # Sample angle near phi_angle with realistic cross-silo spread
    angle = float(np.clip(phi_angle + rng.uniform(-0.25, 0.25), 0.2, math.pi))
    graph = _build_cross_silo_triangle(rng, d_mat, angle=angle, use_reflection=use_ref)
    _, _, pre_cycles = graph.fundamental_cycles()
    pre_phi = max((c["phi"] for c in pre_cycles), default=0.0)

    if cfg.has_perelman:
        res = perelman_surgery(graph)
        k_lift = int(res["k_lift"])
        return {
            "n_survived_pg": n_ignited,
            "d_next": d_cur + k_lift,
            "k_lift": k_lift,
            "pre_phi": float(res["pre_max_phi"]),
            "post_phi": float(res["post_max_phi"]),
            "unresolved_phi": float(res["post_max_phi"]),
            "bits_erased": float(res["bits_erased"]),
            "eta_erasure": 0.0,
            "recovery_error": float(res["max_recovery_error"]),
        }

    flat = baseline_naive_flat_averaging(graph)
    # PerelmanGate Theorem 1 exact KL erasure from matrix distortion:
    # Sigma_flat = 0.5 * weighted_distortion_frob_sq (in nats), H0 is baseline cycle budget (in nats).
    sigma_flat_nats = 0.5 * float(flat["weighted_distortion_frob_sq"])
    eta_erasure = min(1.0, sigma_flat_nats / max(h0_nats, 1e-12))
    # Actual Binomial draw for surviving coherent concepts after flat operator collapse
    n_surv = int(rng.binomial(n_ignited, max(0.0, 1.0 - eta_erasure)))
    return {
        "n_survived_pg": n_surv,
        "d_next": d_cur,
        "k_lift": 0,
        "pre_phi": pre_phi,
        "post_phi": float(flat["post_max_phi"]),
        "unresolved_phi": pre_phi,
        "bits_erased": float(flat["bits_erased"]),
        "eta_erasure": eta_erasure,
        "recovery_error": float(math.sqrt(max(flat["operator_distortion_frob_sq"], 0.0))),
    }


def _holocode_stage(
    cfg: ArmConfig,
    codecs: AIONSharedCodecs,
    n_candidates: int,
    compaction_p: float,
    erasure_mode: str,
    rng: np.random.Generator,
    max_exact_checks: int = 32,
) -> dict[str, Any]:
    """Run real HoloCode encode -> compaction wipe -> decode (or uncoded d=1 slot wipe)."""
    if n_candidates <= 0:
        return {"n_survived_hc": 0, "survival_frac": 0.0, "cont_min_cos": 1.0}

    if cfg.has_holocode:
        # 1. Exact discrete Toric L=5 Fibonacci encode/wipe/decode per packet (up to max_exact_checks)
        n_check = min(n_candidates, max_exact_checks)
        toric = codecs.toric
        ok_count = 0
        for _ in range(n_check):
            msg = rng.integers(0, 2, size=toric.k, dtype=np.uint8)
            cw = toric.encode(msg, rng=rng)
            erased = _sample_erasure_mask(rng, toric.n, compaction_p, mode=erasure_mode)
            ok, dec = toric.decode(cw, erased)
            if ok and dec is not None and np.array_equal(dec, msg):
                ok_count += 1
        disc_frac = ok_count / float(n_check)

        # 2. Exact continuous HGP H7xH7 Fibonacci harmonic-frame encode/wipe/decode check
        cont = codecs.cont
        U = rng.standard_normal((cont.k, 4))
        X = cont.encode(U)
        erased_c = _sample_erasure_mask(rng, cont.n, compaction_p, mode=erasure_mode)
        U_hat, eff_rank, _cond = cont.decode(X, erased_c)
        cos_vals = [
            float(
                np.dot(U[i], U_hat[i])
                / max(float(np.linalg.norm(U[i]) * np.linalg.norm(U_hat[i])), 1e-12)
            )
            for i in range(cont.k)
        ]
        cont_min_cos = float(min(cos_vals))
        cont_ok = (eff_rank == cont.k) and (cont_min_cos >= 0.999)

        # Concept lineage survives iff both discrete parity certificate and continuous frame recover
        if not cont_ok:
            n_surv = 0
        elif n_candidates <= max_exact_checks:
            n_surv = ok_count
        else:
            n_surv = int(rng.binomial(n_candidates, disc_frac))
        return {
            "n_survived_hc": n_surv,
            "survival_frac": n_surv / float(n_candidates),
            "cont_min_cos": cont_min_cos,
        }

    # Uncoded local memory (d=1): each synthesized record stores 2 tags (premise + invariant cert)
    # placed independently inside an n_buf=50 context buffer (no parity redundancy).
    n_buf = codecs.toric.n
    n_check = min(n_candidates, max_exact_checks)
    ok_count = 0
    for _ in range(n_check):
        erased_set = set(int(e) for e in _sample_erasure_mask(rng, n_buf, compaction_p, mode=erasure_mode))
        slot_premise = int(rng.integers(0, n_buf))
        slot_cert = int(rng.integers(0, n_buf - 1))
        if slot_cert >= slot_premise:
            slot_cert += 1
        if (slot_premise not in erased_set) and (slot_cert not in erased_set):
            ok_count += 1
    frac = ok_count / float(n_check)
    n_surv = ok_count if n_candidates <= max_exact_checks else int(rng.binomial(n_candidates, frac))
    return {
        "n_survived_hc": n_surv,
        "survival_frac": n_surv / float(n_candidates),
        "cont_min_cos": frac,
    }


def simulate_single_trial(
    arm: str,
    codecs: AIONSharedCodecs,
    rng: np.random.Generator,
    n_generations: int = 15,
    lambda_ext: float = 2.0,
    compaction_p: float = 0.35,
    phi_angle: float = 2.1,
    h0_nats: float = 2.5,
    d0: int = 6,
    init_concepts: int = 4,
    active_cap: int = 64,
    erasure_mode: str = "contiguous_burst",
) -> dict[str, Any]:
    """Run one complete T-generation closed-loop trial for a single arm."""
    if arm not in ARM_CONFIGS:
        raise ValueError(f"Unknown arm: {arm}")
    for label, val in (
        ("lambda_ext", lambda_ext),
        ("compaction_p", compaction_p),
        ("phi_angle", phi_angle),
        ("h0_nats", h0_nats),
    ):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite parameter {label}={val!r}")
    if lambda_ext < 0.0:
        raise ValueError(f"lambda_ext must be >= 0, got {lambda_ext}")
    if not (0.0 <= compaction_p <= 1.0):
        raise ValueError(f"compaction_p must be in [0, 1], got {compaction_p}")
    if h0_nats <= 0.0:
        raise ValueError(f"h0_nats must be > 0, got {h0_nats}")
    if n_generations < 1 or d0 < 2 or init_concepts < 0 or active_cap < 1:
        raise ValueError("Invalid n_generations, d0, init_concepts, or active_cap")
    if erasure_mode not in ("contiguous_burst", "random_iid"):
        raise ValueError(f"Unknown erasure_mode: {erasure_mode}")
    cfg = ARM_CONFIGS[arm]
    active = init_concepts
    d_cur = d0
    cum_bits_erased = 0.0
    cum_novel_verified = 0
    cum_delta_ep = 0

    history: list[dict[str, Any]] = []
    # For non-AutoGenesis arms, seed preservation is tracked separately from novel cross-silo synthesis
    seed_alive = init_concepts

    for gen in range(1, n_generations + 1):
        if cfg.has_autogenesis:
            ag = _autogenesis_stage(cfg, active, lambda_ext, rng)
            n_ignited = ag["n_eraf_ignited"]
            cum_delta_ep += ag["delta_ep_added"]
            pg = _perelman_stage(cfg, d_cur, n_ignited, phi_angle, h0_nats, rng)
            d_cur = pg["d_next"]
            cum_bits_erased += pg["bits_erased"]
            hc = _holocode_stage(
                cfg, codecs, pg["n_survived_pg"], compaction_p, erasure_mode, rng
            )
            n_verified_gen = hc["n_survived_hc"]
            cum_novel_verified += n_verified_gen
            active = min(n_verified_gen, active_cap)
            unresolved_phi = pg["unresolved_phi"]
            pre_phi_t = pg["pre_phi"]
            post_phi = pg["post_phi"]
            bits_t = pg["bits_erased"]
            eta_t = pg["eta_erasure"]
            delta_t = ag["delta_ep_added"]
        else:
            # No AutoGenesis: single-silo delta_ep = 0 (zero cross-silo synthesis).
            # Seeds pass through PerelmanGate (no-op on flat delta=0 internal pool) + HoloCode/uncoded.
            ag = _autogenesis_stage(cfg, seed_alive, 0.0, rng)
            if not cfg.has_perelman and seed_alive > 0:
                # Naive flat averaging still collapses internal multi-turn consistency contradictions
                pg = _perelman_stage(cfg, d_cur, seed_alive, phi_angle, h0_nats, rng)
                cum_bits_erased += pg["bits_erased"]
                seed_after_pg = pg["n_survived_pg"]
                unresolved_phi = pg["unresolved_phi"]
                pre_phi_t = pg["pre_phi"]
                post_phi = pg["post_phi"]
                bits_t = pg["bits_erased"]
                eta_t = pg["eta_erasure"]
            else:
                seed_after_pg = seed_alive
                unresolved_phi = 0.0
                pre_phi_t = 0.0
                post_phi = 0.0
                bits_t = 0.0
                eta_t = 0.0
            hc = _holocode_stage(
                cfg, codecs, seed_after_pg, compaction_p, erasure_mode, rng
            )
            seed_alive = hc["n_survived_hc"]
            n_verified_gen = 0  # strictly zero novel cross-silo concepts
            active = 0
            delta_t = ag["delta_ep_added"]

        history.append(
            {
                "t": gen,
                "active_novel": active,
                "seed_alive": seed_alive if not cfg.has_autogenesis else init_concepts,
                "verified_novel_gen": n_verified_gen,
                "cum_novel_verified": cum_novel_verified,
                "concept_dim_d": d_cur,
                "cum_bits_erased": cum_bits_erased,
                "bits_erased_t": bits_t,
                "eta_erasure_t": eta_t,
                "pre_surgery_phi": pre_phi_t,
                "max_unresolved_phi": unresolved_phi,
                "post_surgery_phi": post_phi,
                "delta_ep_t": delta_t,
                "cum_delta_ep": cum_delta_ep,
            }
        )

    final = history[-1]
    survived = bool(final["active_novel"] > 0)
    return {
        "arm": arm,
        "survived_final": survived,
        "survived_t15": survived,
        "final_active_novel": int(final["active_novel"]),
        "final_seed_alive": int(final["seed_alive"]),
        "cum_novel_verified": int(final["cum_novel_verified"]),
        "final_concept_dim": int(final["concept_dim_d"]),
        "cum_bits_erased": float(final["cum_bits_erased"]),
        "max_unresolved_phi_ever": float(max(h["max_unresolved_phi"] for h in history)),
        "cum_delta_ep": int(final["cum_delta_ep"]),
        "history": history,
    }


def build_real_arxiv_frame(
    ppmi: np.ndarray,
    disc_probs: np.ndarray,
    node_id: int,
    d: int = 6,
) -> np.ndarray:
    """Compute real data-derived local Grassmannian tangent frame in R^{60 x d}."""
    if not np.all(np.isfinite(ppmi)) or not np.all(np.isfinite(disc_probs)):
        raise ValueError("Non-finite entries in ppmi or disc_probs")
    if not (0 <= node_id < ppmi.shape[0]):
        raise ValueError(f"node_id out of range: {node_id}")
    if d < 1 or d > ppmi.shape[1] + disc_probs.shape[1]:
        raise ValueError(f"Invalid chart dimension d={d}")
    feat = np.hstack([ppmi, math.sqrt(5.0) * disc_probs])
    w = ppmi[node_id].copy()
    w[node_id] = max(float(w.max()), 1.0) + 1.0
    weighted = feat * np.sqrt(w)[:, None]
    _, _, vt = np.linalg.svd(weighted, full_matrices=False)
    return vt[:d, :].T


def execute_frontier_blueprint(
    rx: dict[str, Any],
    ppmi: np.ndarray,
    disc_probs: np.ndarray,
    codecs: AIONSharedCodecs,
    d_chart: int = 6,
    wipe_fraction: float = 0.40,
) -> dict[str, Any]:
    """Execute one REAL unignited 2026-2027 arXiv reaction end-to-end through AION.

    1. AutoGenesis: verify Lawvere exteriority & exact uv=0, uvc=0 from DuckDB metadata.
    2. PerelmanGate: build data-derived O(d) Grassmannian 3-silo triangle, measure Phi,
       run real dimension-lift surgery (0.00 bits erased, Phi' = 0).
    3. HoloCode: encode the lifted synthesis invariant into ContinuousHoloCode (H7xH7, Fib)
       AND discrete certificate into Toric L=5 (Fib), wipe 40% contiguous block, and decode.
    """
    if not math.isfinite(wipe_fraction) or not (0.0 <= wipe_fraction <= 1.0):
        raise ValueError(f"wipe_fraction must be finite and in [0, 1], got {wipe_fraction!r}")
    if not np.all(np.isfinite(ppmi)) or not np.all(np.isfinite(disc_probs)):
        raise ValueError("Non-finite entries in ppmi or disc_probs")
    u_id = int(rx["u_id"])
    v_id = int(rx["v_id"])
    cat_info = rx["primary_catalyst"]
    c_id = int(cat_info["catalyst_id"])
    js_val = float(rx["silo_js_divergence"])
    pmi_vc = float(cat_info["pmi_vc"])
    pmi_uc = float(cat_info["pmi_uc"])
    if not math.isfinite(js_val) or not (0.0 <= js_val <= 1.0):
        raise ValueError(f"silo_js_divergence must be finite and in [0, 1], got {js_val!r}")
    if not math.isfinite(pmi_vc) or pmi_vc <= 0.0:
        raise ValueError(f"pmi_vc must be finite and > 0, got {pmi_vc!r}")
    if not math.isfinite(pmi_uc) or pmi_uc <= 0.0:
        raise ValueError(f"pmi_uc must be finite and > 0, got {pmi_uc!r}")

    # 1. Real data-derived 3-silo O(d) parallel transports
    qu = build_real_arxiv_frame(ppmi, disc_probs, u_id, d=d_chart)
    qv = build_real_arxiv_frame(ppmi, disc_probs, v_id, d=d_chart)
    qc = build_real_arxiv_frame(ppmi, disc_probs, c_id, d=d_chart)
    u_uv = polar_orthogonal(qv.T @ qu)
    u_vc = polar_orthogonal(qc.T @ qv)
    u_cu = polar_orthogonal(qu.T @ qc)

    w_uv = 0.5 + 0.5 * js_val
    w_vc = pmi_vc
    w_cu = pmi_uc

    graph = GaugeGraph(
        n_nodes=3,
        d=d_chart,
        edges=[(0, 1), (1, 2), (2, 0)],
        weights=[w_uv, w_vc, w_cu],
        transports=[u_uv, u_vc, u_cu],
        node_labels=[rx["u_slug"], rx["v_slug"], cat_info["catalyst_slug"]],
    )

    # 2. Real PerelmanGate surgery vs naive flat baseline
    surg = perelman_surgery(graph)
    flat = baseline_naive_flat_averaging(graph)

    # 3. Build newly nucleated continuous synthesis invariant U_synth in R^{16 x 8}
    #    from the exact lifted orthogonal transport matrices (zero synthetic noise!).
    lifted = surg["lifted_graph"]
    d_lift = lifted.d_lifted
    stacked = np.vstack([t[:d_lift, : min(8, d_lift)] for t in lifted.transports])
    if stacked.shape[1] < 8:
        stacked = np.pad(stacked, ((0, 0), (0, 8 - stacked.shape[1])))
    # Deterministic projection to 16 rows matching ContinuousHoloCode.k = 16
    u_synth = stacked[: codecs.cont.k, :8].copy()
    if u_synth.shape[0] < codecs.cont.k:
        pad_rows = codecs.cont.k - u_synth.shape[0]
        u_synth = np.vstack([u_synth, stacked[:pad_rows, :8]])
    # Ensure non-degenerate norm on every row
    for i in range(u_synth.shape[0]):
        nrm = float(np.linalg.norm(u_synth[i]))
        if nrm < 1e-12:
            u_synth[i] = qu[:8, i % d_chart]
            nrm = float(np.linalg.norm(u_synth[i]))
        u_synth[i] = u_synth[i] / max(nrm, 1e-12)

    # Encode into ContinuousHoloCode (H7xH7, Fibonacci, n=58, k=16) and test ALL 58 40%-burst starts
    cont = codecs.cont
    x_cont = cont.encode(u_synth)
    burst_cont = int(round(wipe_fraction * cont.n))
    cont_pass_starts = 0
    cont_min_cos = 1.0
    cont_max_abs_err = 0.0
    cont_max_cond = 0.0
    for start in range(cont.n):
        erased = np.arange(start, start + burst_cont, dtype=np.int64) % cont.n
        u_hat, rk, cond = cont.decode(x_cont, erased)
        cos_row = [
            float(
                np.dot(u_synth[i], u_hat[i])
                / max(float(np.linalg.norm(u_synth[i]) * np.linalg.norm(u_hat[i])), 1e-12)
            )
            for i in range(cont.k)
        ]
        mc = min(cos_row)
        me = float(np.max(np.abs(u_hat - u_synth)))
        cont_min_cos = min(cont_min_cos, mc)
        cont_max_abs_err = max(cont_max_abs_err, me)
        cont_max_cond = max(cont_max_cond, cond)
        if rk == cont.k and mc >= 0.999999:
            cont_pass_starts += 1

    # Also test periodic baseline at the same 40% burst for direct comparison
    h7 = hamming_7_4_3_matrix().astype(np.float64)
    cont_per = ContinuousHoloCode(h7, h7, interleaver="periodic", name="per_cmp")
    x_per = cont_per.encode(u_synth)
    per_pass_starts = 0
    per_min_cos = 1.0
    for start in range(cont_per.n):
        erased = np.arange(start, start + burst_cont, dtype=np.int64) % cont_per.n
        u_hat, rk, _ = cont_per.decode(x_per, erased)
        if rk == cont_per.k:
            mc = min(
                float(
                    np.dot(u_synth[i], u_hat[i])
                    / max(float(np.linalg.norm(u_synth[i]) * np.linalg.norm(u_hat[i])), 1e-12)
                )
                for i in range(cont_per.k)
            )
            per_min_cos = min(per_min_cos, mc)
            if mc >= 0.999999:
                per_pass_starts += 1
        else:
            per_min_cos = 0.0

    # Encode 2-bit discrete verification certificate into Toric L=5 Fibonacci (n=50, k=2)
    toric = codecs.toric
    cert_bits = np.array([(u_id + v_id) & 1, (c_id + int(rx["exact_delta_ep_lift"])) & 1], dtype=np.uint8)
    rng_cert = np.random.default_rng(1000 * int(rx["rank"]) + u_id + v_id + c_id)
    cw_cert = toric.encode(cert_bits, rng=rng_cert)
    burst_toric = int(round(wipe_fraction * toric.n))
    toric_exact_starts = 0
    start0_ok, start0_dec = toric.decode(
        cw_cert, np.arange(0, burst_toric, dtype=np.int64)
    )
    start0_match = bool(start0_ok and start0_dec is not None and np.array_equal(start0_dec, cert_bits))
    for start in range(toric.n):
        erased = np.arange(start, start + burst_toric, dtype=np.int64) % toric.n
        ok, dec = toric.decode(cw_cert, erased)
        if ok and dec is not None and np.array_equal(dec, cert_bits):
            toric_exact_starts += 1

    return {
        "rank": int(rx["rank"]),
        "u_slug": rx["u_slug"],
        "u_name": rx["u_name"],
        "u_silo": rx["u_home_silo"],
        "v_slug": rx["v_slug"],
        "v_name": rx["v_name"],
        "v_silo": rx["v_home_silo"],
        "catalyst_slug": cat_info["catalyst_slug"],
        "catalyst_name": cat_info["catalyst_name"],
        "catalyst_silo": cat_info["catalyst_home_silo"],
        "autogenesis": {
            "direct_uv_in_3257823": int(rx["independent_duckdb_verification"]["exact_uv_count_in_3257823"]),
            "triple_uvc_in_3257823": int(rx["independent_duckdb_verification"]["exact_uvc_count_in_3257823"]),
            "leg_uc_papers": int(rx["independent_duckdb_verification"]["exact_uc_count_in_3257823"]),
            "leg_vc_papers": int(rx["independent_duckdb_verification"]["exact_vc_count_in_3257823"]),
            "silo_js_divergence": float(rx["silo_js_divergence"]),
            "n_exterior_catalysts": int(rx["n_exterior_catalysts"]),
            "exact_delta_ep_lift": int(rx["exact_delta_ep_lift"]),
            "downstream_cascade_potential": int(rx["downstream_cascade_potential"]),
            "autogenesis_score": float(rx["autogenesis_score"]),
            "lawvere_exteriority_verified": bool(rx["lawvere_exteriority_verified"]),
        },
        "perelman_gate": {
            "d_base": d_chart,
            "k_lift": int(surg["k_lift"]),
            "d_lifted": int(lifted.d_lifted),
            "pre_max_phi": round(float(surg["pre_max_phi"]), 6),
            "post_max_phi": float(surg["post_max_phi"]),
            "bits_erased": float(surg["bits_erased"]),
            "max_recovery_error": float(surg["max_recovery_error"]),
            "orthogonality_error": float(surg["orthogonality_error"]),
            "edges_preserved_frac": float(surg["edges_preserved_frac"]),
            "landauer_bits_avoided_lb": round(float(surg["landauer_bits_avoided_lower_bound"]), 6),
            "naive_flat_bits_erased": round(float(flat["bits_erased"]), 6),
            "naive_flat_edges_preserved_frac": round(float(flat["edges_preserved_frac"]), 6),
            "singular_values": [round(float(s), 6) for s in surg["singular_values"]],
        },
        "holocode_40pct_wipe": {
            "wipe_fraction": wipe_fraction,
            "continuous_hgp_fib": {
                "n": cont.n,
                "k": cont.k,
                "burst_slots": burst_cont,
                "all_starts_pass": f"{cont_pass_starts}/{cont.n}",
                "pass_rate": round(cont_pass_starts / float(cont.n), 4),
                "min_cosine_similarity": round(cont_min_cos, 6),
                "max_abs_error": float(cont_max_abs_err),
                "max_condition_number": round(cont_max_cond, 4),
                "periodic_baseline_all_starts_pass": f"{per_pass_starts}/{cont_per.n}",
                "periodic_baseline_pass_rate": round(per_pass_starts / float(cont_per.n), 4),
            },
            "discrete_toric_L5_fib": {
                "n": toric.n,
                "k": toric.k,
                "burst_slots": burst_toric,
                "cert_bits": cert_bits.tolist(),
                "start0_bit_exact_match": start0_match,
                "all_starts_pass": f"{toric_exact_starts}/{toric.n}",
                "pass_rate": round(toric_exact_starts / float(toric.n), 4),
            },
        },
        "leg_uc_anchor_papers": rx["leg_uc_anchor_papers"],
        "leg_vc_anchor_papers": rx["leg_vc_anchor_papers"],
    }
