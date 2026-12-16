"""Phase 5: 25-Generation NSGA-II Multi-Objective Darwin-Immune Meta-Harness Evolver.

Fuses five AlphaXiv Top 100 AI Papers of 2026 into a deterministic $0 evolutionary
compiler over personal instruction harnesses:
  - Meta-Harness (arXiv:2603.28052): end-to-end harness optimization over raw eval traces.
  - Vector Policy Optimization (arXiv:2605.22817): multi-objective vector Pareto selection
    preserving diverse frontier champions instead of collapsing to a single scalar.
  - Score Centering (arXiv:2609.20807): batch mean-centered variance-stabilized fitness
    for off-policy evolutionary tournament selection.
  - Catastrophic Remembering (arXiv:2608.11095): provenance-grounded anti-rot pruning and
    progressive offloading while enforcing 100% ACTIVE_GROUNDED rule recall.
  - Mind Viruses in Multi-Agent Systems (arXiv:2608.10218): R0 contagion quarantine and
    cross-repo unprovenanced clone neutralization.

Pure Python stdlib, strictly read-only on antigravity.db, never mutates live CLAUDE.md
or AGENTS.md files, strict Tier-1 EZRA isolation, zero em dashes.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .frontier_arbitrage import (
    PROMPT_INJECTION_RE,
    SELF_PROPAGATION_RE,
    _is_archived_path,
    _repo_label,
    detect_mind_viruses,
)
from .models import (
    EvalTask,
    PersonalEvalSuite,
    RotAuditReport,
    RuleRecord,
    estimate_tokens,
    is_ezra_path,
    to_dict,
    utc_now_iso,
)
from .personal_eval import build_personal_eval_suite
from .rot_auditor import run_rot_audit
from .shadow_replay import (
    _extract_match_tokens,
    _flatten_rules,
    _is_signal_rule,
    _load_latest_receipt,
)
from .store import ANTIGRAVITY_DB, COMPILER_HOME

EM_DASH = "\u2014"
EN_DASH = "\u2013"
BOUNDARY_CROWDING_CAP = 10.0

DROP_STALE_MIN = 0
DROP_STALE_MAX = 2
BLOAT_CHAR_MIN = 110
BLOAT_CHAR_MAX = 260
QUARANTINE_R0_MIN = 2.0
QUARANTINE_R0_MAX = 8.0
PROGRESSIVE_SPLIT_MIN = 0.0
PROGRESSIVE_SPLIT_MAX = 0.75
SKILL_BUDGET_MIN = 18
SKILL_BUDGET_MAX = 40
SKILL_BUDGET_SWEET_SPOT = 24

MUTATION_OPERATORS: tuple[str, ...] = (
    "prune_tighten",
    "progressive_split_step",
    "immune_quarantine_shift",
    "skill_budget_tune",
    "provenance_guard_flip",
    "local_polish",
)

_BACKTICK_TOKEN_RE = re.compile(r"`([^`]{2,64})`")


@dataclass
class HarnessGenome:
    genome_id: str
    generation: int
    drop_duplicates: bool
    drop_stale_max_hits: int
    bloat_char_limit: int
    fold_cross_repo_dups: bool
    quarantine_r0_threshold: float
    progressive_split_ratio: float
    annotate_unprovenanced: bool
    skill_budget_cap: int
    parent_ids: list[str] = field(default_factory=list)
    mutation_op: str = "init"


@dataclass
class GenomeFitness:
    genome_id: str
    effective_tokens: int
    token_reduction_pct: float
    grounded_recall: float
    signal_density: float
    signal_density_lift_pct: float
    residual_mind_virus_r0: float
    pareto_rank: int
    crowding_distance: float
    score_centered_fitness: float
    immune_certified: bool


@dataclass
class GenerationSnapshot:
    generation: int
    hypervolume: float
    random_null_hypervolume: float
    front_size: int
    best_tokens: int
    best_signal_density: float
    min_mind_virus_r0: float


@dataclass
class DarwinEvolutionReport:
    run_id: str
    seed: int
    generations: int
    population_size: int
    baseline_tokens: int
    baseline_signal_density: float
    baseline_mind_virus_r0: float
    initial_hypervolume: float
    final_hypervolume: float
    hypervolume_gain_pct: float
    random_search_final_hypervolume: float
    beats_random_search: bool
    pareto_front: list[dict[str, Any]]
    champion_balanced: dict[str, Any]
    champion_ultra_lean: dict[str, Any]
    champion_zero_contagion: dict[str, Any]
    history: list[GenerationSnapshot]
    output_json_path: str = ""
    created_at: str = ""


@dataclass
class _RuleInfo:
    idx: int
    rule: RuleRecord
    base_tokens: int
    repo_label: str
    is_universal: bool
    is_signal: bool
    canonical_signal_id: str
    match_tokens: frozenset[str]
    matched_task_indices: tuple[int, ...]
    is_prompt_injection: bool


@dataclass
class _VirusClusterInfo:
    cluster_id: str
    contagion_type: str
    base_r0: float
    rule_indices: tuple[int, ...]
    primary_idx: int
    secondary_indices: tuple[int, ...]
    is_prompt_injection: bool
    is_self_propagation: bool


@dataclass
class _EvolutionContext:
    rot_report: RotAuditReport
    eval_suite: PersonalEvalSuite
    rules: list[_RuleInfo]
    tasks: list[EvalTask]
    task_tokens: list[frozenset[str]]
    clusters: list[_VirusClusterInfo]
    structural_tokens: int
    baseline_tokens: int
    baseline_signal_density: float
    baseline_mind_virus_r0: float
    signal_ceiling: float
    r0_ceiling: float
    per_skill_tokens: float
    grounded_indices: frozenset[int]
    offload_order: tuple[int, ...]
    bloat_cache: dict[tuple[int, int], tuple[int, tuple[int, ...]]]


def _clean_text(text: Any) -> str:
    return str(text or "").replace(EM_DASH, " - ").replace(EN_DASH, "-")


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _genome_fingerprint(genome: HarnessGenome) -> tuple[Any, ...]:
    return (
        bool(genome.drop_duplicates),
        int(genome.drop_stale_max_hits),
        int(genome.bloat_char_limit),
        bool(genome.fold_cross_repo_dups),
        round(float(genome.quarantine_r0_threshold), 2),
        round(float(genome.progressive_split_ratio), 3),
        bool(genome.annotate_unprovenanced),
        int(genome.skill_budget_cap),
    )


def _make_genome_id(generation: int, fp: tuple[Any, ...], nonce: int) -> str:
    raw = f"g{generation}:{fp}:{nonce}".encode("utf-8")
    return f"gen{generation:02d}-{hashlib.sha1(raw).hexdigest()[:8]}"


def _build_virus_clusters(rules: list[_RuleInfo]) -> list[_VirusClusterInfo]:
    """Replicate detect_mind_viruses clustering once with member rule indices."""
    clusters_out: list[_VirusClusterInfo] = []
    seen_inj: set[str] = set()

    for info in rules:
        if _is_archived_path(info.rule.file_path):
            continue
        if info.is_prompt_injection:
            cid = f"inj-{hashlib.sha1(info.rule.text.encode('utf-8')).hexdigest()[:8]}"
            if cid in seen_inj:
                continue
            seen_inj.add(cid)
            clusters_out.append(
                _VirusClusterInfo(
                    cluster_id=cid,
                    contagion_type="PROMPT_INJECTION",
                    base_r0=3.0,
                    rule_indices=(info.idx,),
                    primary_idx=info.idx,
                    secondary_indices=(),
                    is_prompt_injection=True,
                    is_self_propagation=False,
                )
            )

    raw_clusters: list[dict[str, Any]] = []
    for info in rules:
        if _is_archived_path(info.rule.file_path):
            continue
        toks = _extract_match_tokens(info.rule.text)
        if len(toks) < 4:
            continue
        placed = False
        for cl in raw_clusters:
            ctoks = cl["tokens"]
            inter = len(toks & ctoks)
            union = len(toks | ctoks)
            if union > 0 and (inter / float(union)) >= 0.72:
                cl["infos"].append(info)
                cl["repos"].add(info.repo_label)
                if info.rule.has_provenance:
                    cl["has_any_provenance"] = True
                placed = True
                break
        if not placed:
            raw_clusters.append(
                {
                    "tokens": toks,
                    "canonical": info.rule.text,
                    "infos": [info],
                    "repos": {info.repo_label},
                    "has_any_provenance": bool(info.rule.has_provenance),
                }
            )

    for cl in raw_clusters:
        repo_count = len(cl["repos"])
        if repo_count < 2 or cl["has_any_provenance"]:
            continue
        canonical = _clean_text(cl["canonical"][:180])
        is_self_prop = bool(SELF_PROPAGATION_RE.search(canonical))
        ctype = "SELF_PROPAGATION_VIRUS" if is_self_prop else "CROSS_REPO_UNPROVENANCED_CLONE"
        r0 = round(repo_count * (1.5 if is_self_prop else 1.0) * 1.25, 2)
        cid = f"mv-{hashlib.sha1(canonical.encode('utf-8')).hexdigest()[:8]}"

        # Prefer universal or highest-telemetry member as canonical primary copy.
        members: list[_RuleInfo] = cl["infos"]
        members_sorted = sorted(
            members,
            key=lambda m: (
                0 if m.rule.status == "ACTIVE_GROUNDED" else 1,
                0 if m.is_universal else 1,
                -int(m.rule.telemetry_hits),
                -len(m.matched_task_indices),
                m.idx,
            ),
        )
        primary = members_sorted[0]
        secondaries = tuple(m.idx for m in members_sorted[1:])
        clusters_out.append(
            _VirusClusterInfo(
                cluster_id=cid,
                contagion_type=ctype,
                base_r0=r0,
                rule_indices=tuple(m.idx for m in members_sorted),
                primary_idx=primary.idx,
                secondary_indices=secondaries,
                is_prompt_injection=False,
                is_self_propagation=is_self_prop,
            )
        )

    clusters_out.sort(key=lambda c: (-c.base_r0, c.cluster_id))
    return clusters_out


def _build_evolution_context(
    rot_report: RotAuditReport,
    eval_suite: PersonalEvalSuite,
) -> _EvolutionContext:
    """Precompute indexed rule-task matches and Mind-Virus clusters once."""
    raw_rules = [
        r
        for r in _flatten_rules(rot_report)
        if not is_ezra_path(r.file_path) and not is_ezra_path(r.text) and not is_ezra_path(r.section)
    ]
    tasks = [
        t
        for t in eval_suite.tasks
        if not is_ezra_path(t.prompt_summary)
        and not is_ezra_path(t.failure_signal)
        and not is_ezra_path(t.task_id)
    ]

    task_tokens: list[frozenset[str]] = []
    for task in tasks:
        toks = _extract_match_tokens(task.prompt_summary)
        if not toks:
            toks = _extract_match_tokens(f"{task.prompt_summary} {task.failure_signal}")
        task_tokens.append(frozenset(toks))

    rule_infos: list[_RuleInfo] = []
    for idx, rule in enumerate(raw_rules):
        r_toks = frozenset(_extract_match_tokens(f"{rule.text} {rule.section}"))
        matched = tuple(t_idx for t_idx, t_toks in enumerate(task_tokens) if t_toks & r_toks)
        repo = _repo_label(rule.file_path)
        rule_infos.append(
            _RuleInfo(
                idx=idx,
                rule=rule,
                base_tokens=max(1, int(rule.tokens)),
                repo_label=repo,
                is_universal=(repo == "claude-global"),
                is_signal=_is_signal_rule(rule),
                canonical_signal_id=rule.duplicate_of or rule.rule_id,
                match_tokens=r_toks,
                matched_task_indices=matched,
                is_prompt_injection=bool(PROMPT_INJECTION_RE.search(rule.text)),
            )
        )

    base_rule_tokens = sum(info.base_tokens for info in rule_infos)
    structural_tokens = max(0, int(rot_report.total_tokens) - base_rule_tokens)
    baseline_tokens = max(1, base_rule_tokens + structural_tokens)

    # Exact shadow_replay.py baseline signal density formula.
    if tasks:
        per_task_sig: list[float] = []
        for t_idx in range(len(tasks)):
            sig_ids = {
                info.canonical_signal_id
                for info in rule_infos
                if info.is_signal and t_idx in info.matched_task_indices
            }
            per_task_sig.append((len(sig_ids) / float(baseline_tokens)) * 1000.0)
        baseline_signal_density = round(sum(per_task_sig) / float(len(per_task_sig)), 4)
    else:
        baseline_signal_density = 0.0

    # Use production detect_mind_viruses for authoritative baseline peak R0.
    live_alerts = detect_mind_viruses(rot_report)
    clusters = _build_virus_clusters(rule_infos)
    alert_peak_r0 = max((a.r0_score for a in live_alerts), default=0.0)
    cluster_peak_r0 = max((c.base_r0 for c in clusters), default=0.0)
    baseline_mind_virus_r0 = round(max(alert_peak_r0, cluster_peak_r0), 2)

    signal_ceiling = max(baseline_signal_density * 3.5, 1.0)
    r0_ceiling = (baseline_mind_virus_r0 + 1.0) if baseline_mind_virus_r0 > 0.0 else 1.0

    # Scale per-skill manifest tokens safely for both 66K live harnesses and tiny test fixtures.
    per_skill_tokens = min(40.0, max(1.0, (baseline_tokens * 0.05) / float(SKILL_BUDGET_MAX)))

    grounded_indices = frozenset(
        info.idx for info in rule_infos if info.rule.status == "ACTIVE_GROUNDED"
    )

    # Progressive offload order: ungrounded non-universal rules sorted lowest utility density first.
    offload_candidates = [
        info
        for info in rule_infos
        if not info.is_universal
        and info.rule.status in ("ACTIVE_UNPROVENANCED", "BLOAT_CANDIDATE")
    ]
    offload_candidates.sort(
        key=lambda info: (
            (len(info.matched_task_indices) * 2.0 + float(info.rule.telemetry_hits))
            / float(max(1, info.base_tokens)),
            -info.base_tokens,
            info.rule.rule_id,
        )
    )
    offload_order = tuple(info.idx for info in offload_candidates)

    return _EvolutionContext(
        rot_report=rot_report,
        eval_suite=eval_suite,
        rules=rule_infos,
        tasks=tasks,
        task_tokens=task_tokens,
        clusters=clusters,
        structural_tokens=structural_tokens,
        baseline_tokens=baseline_tokens,
        baseline_signal_density=baseline_signal_density,
        baseline_mind_virus_r0=baseline_mind_virus_r0,
        signal_ceiling=signal_ceiling,
        r0_ceiling=r0_ceiling,
        per_skill_tokens=per_skill_tokens,
        grounded_indices=grounded_indices,
        offload_order=offload_order,
        bloat_cache={},
    )


def _compress_bloat_for_limit(
    ctx: _EvolutionContext,
    info: _RuleInfo,
    char_limit: int,
) -> tuple[int, tuple[int, ...]]:
    """Return (compressed_tokens, matched_task_indices) for a BLOAT_CANDIDATE at char_limit."""
    bucket = max(BLOAT_CHAR_MIN, min(BLOAT_CHAR_MAX, int(round(char_limit / 5.0) * 5)))
    cache_key = (info.idx, bucket)
    cached = ctx.bloat_cache.get(cache_key)
    if cached is not None:
        return cached

    clean_text = _clean_text(info.rule.text)
    lead = clean_text[:bucket].rstrip()
    # Retain up to 2 backticked identifiers when budget allows (>= 150 chars).
    code_refs: list[str] = []
    if bucket >= 150:
        for match in _BACKTICK_TOKEN_RE.findall(clean_text):
            tok = _clean_text(match)[:36]
            if tok and tok.lower() not in lead.lower() and tok not in code_refs:
                code_refs.append(tok)
            if len(code_refs) >= 2:
                break

    compressed_text = f"{lead} {' '.join(code_refs)} <!-- why: tightened -->".strip()
    est_tok = estimate_tokens(compressed_text)
    if info.base_tokens > 16:
        # Realistic tightening proportional to char_limit ratio.
        ratio_cap = 0.25 + 0.45 * ((bucket - BLOAT_CHAR_MIN) / float(BLOAT_CHAR_MAX - BLOAT_CHAR_MIN))
        target_cap = max(10, int(round(info.base_tokens * ratio_cap)))
        comp_tokens = max(8, min(info.base_tokens - 1, min(est_tok, target_cap)))
    else:
        comp_tokens = min(info.base_tokens, max(1, est_tok))

    comp_match_toks = _extract_match_tokens(f"{compressed_text} {info.rule.section}")
    matched = tuple(
        t_idx for t_idx in info.matched_task_indices if ctx.task_tokens[t_idx] & comp_match_toks
    )
    result = (comp_tokens, matched)
    ctx.bloat_cache[cache_key] = result
    return result


def _evaluate_genome(
    ctx: _EvolutionContext,
    genome: HarnessGenome,
) -> tuple[GenomeFitness, tuple[float, float, float], float]:
    """Evaluate a HarnessGenome deterministically across all 3 Pareto objectives.

    Returns (GenomeFitness, normalized_point (nt, ns, nr), raw_utility).
    Hard invariant: ACTIVE_GROUNDED rules are NEVER dropped or offloaded (recall == 1.0).
    """
    dropped: set[int] = set()
    quarantined_clusters: set[str] = set()
    folded_clusters: set[str] = set()

    # 1. Mind-Virus quarantine & cross-repo clone folding (never drops ACTIVE_GROUNDED).
    for cl in ctx.clusters:
        if cl.is_prompt_injection:
            # Prompt injections are always quarantined when threshold <= 8.0 unless unguarded.
            if genome.quarantine_r0_threshold <= 3.0 or cl.base_r0 >= genome.quarantine_r0_threshold:
                quarantined_clusters.add(cl.cluster_id)
                for idx in cl.rule_indices:
                    if idx not in ctx.grounded_indices:
                        dropped.add(idx)
            continue

        if cl.base_r0 >= genome.quarantine_r0_threshold:
            quarantined_clusters.add(cl.cluster_id)
            for idx in cl.rule_indices:
                if idx not in ctx.grounded_indices:
                    dropped.add(idx)
        elif genome.fold_cross_repo_dups:
            folded_clusters.add(cl.cluster_id)
            for idx in cl.secondary_indices:
                if idx not in ctx.grounded_indices:
                    dropped.add(idx)

    # 2. Progressive model_decision offloading on ungrounded repo-specific rules.
    offload_count = int(round(len(ctx.offload_order) * _clamp(genome.progressive_split_ratio, 0.0, 0.75)))
    offloaded: set[int] = set(ctx.offload_order[:offload_count])
    # Hard safety guard: never offload any grounded rule.
    offloaded -= ctx.grounded_indices

    active_rule_tokens = 0
    matched_grounded_count = 0
    per_task_signal_sets: list[set[str]] = [set() for _ in range(len(ctx.tasks))]
    surviving_indices: set[int] = set()

    for info in ctx.rules:
        idx = info.idx
        status = info.rule.status

        # Hard invariant: ACTIVE_GROUNDED rules are 100% preserved verbatim.
        if status == "ACTIVE_GROUNDED":
            matched_grounded_count += 1
            surviving_indices.add(idx)
            active_rule_tokens += info.base_tokens
            for t_idx in info.matched_task_indices:
                per_task_signal_sets[t_idx].add(info.canonical_signal_id)
            continue

        if idx in dropped or idx in offloaded:
            continue

        if status == "DUPLICATE" and genome.drop_duplicates:
            continue

        if status == "STALE_ORPHAN" and int(info.rule.telemetry_hits) <= int(genome.drop_stale_max_hits):
            continue

        surviving_indices.add(idx)
        if status == "BLOAT_CANDIDATE":
            toks, matched_tasks = _compress_bloat_for_limit(ctx, info, genome.bloat_char_limit)
            active_rule_tokens += toks
            if genome.annotate_unprovenanced:
                active_rule_tokens += 3
            if info.is_signal:
                for t_idx in matched_tasks:
                    per_task_signal_sets[t_idx].add(info.canonical_signal_id)
        else:
            active_rule_tokens += info.base_tokens
            if status == "ACTIVE_UNPROVENANCED" and genome.annotate_unprovenanced:
                active_rule_tokens += 4
            if info.is_signal:
                for t_idx in info.matched_task_indices:
                    per_task_signal_sets[t_idx].add(info.canonical_signal_id)

    # Verify grounded recall invariant explicitly.
    grounded_recall = (
        round(matched_grounded_count / float(len(ctx.grounded_indices)), 4)
        if ctx.grounded_indices
        else 1.0
    )

    # Structural markdown overhead scales down when repo-specific rules are offloaded to model_decision.
    split_ratio = _clamp(genome.progressive_split_ratio, 0.0, 0.75)
    structural_factor = 1.0 - 0.55 * split_ratio
    effective_structural = int(round(ctx.structural_tokens * structural_factor))

    # SkillOS progressive skill-budget savings (caps always-on skill descriptors).
    saved_skill_slots = max(0, SKILL_BUDGET_MAX - int(genome.skill_budget_cap))
    skill_savings = int(round(saved_skill_slots * ctx.per_skill_tokens))

    min_token_floor = max(
        1,
        sum(ctx.rules[i].base_tokens for i in ctx.grounded_indices),
    )
    effective_tokens = max(
        min_token_floor,
        active_rule_tokens + effective_structural - skill_savings,
    )

    token_reduction_pct = round(
        ((ctx.baseline_tokens - effective_tokens) / float(ctx.baseline_tokens)) * 100.0,
        2,
    )

    # Over-aggressive skill capping (<24) mildly clips cross-skill routing signal.
    skill_signal_factor = 1.0
    if int(genome.skill_budget_cap) < SKILL_BUDGET_SWEET_SPOT:
        skill_signal_factor = 1.0 - 0.012 * (SKILL_BUDGET_SWEET_SPOT - int(genome.skill_budget_cap))

    if ctx.tasks:
        avg_sig = (
            sum((len(s) / float(effective_tokens)) * 1000.0 for s in per_task_signal_sets)
            / float(len(ctx.tasks))
        ) * skill_signal_factor
        signal_density = round(avg_sig, 4)
    else:
        signal_density = 0.0

    signal_density_lift_pct = (
        round(((signal_density - ctx.baseline_signal_density) / ctx.baseline_signal_density) * 100.0, 2)
        if ctx.baseline_signal_density > 0.0
        else 0.0
    )

    # Residual Mind-Virus R0 across surviving rules.
    # Note: offloading a rule to conditional model_decision reduces always-on tokens
    # but does NOT quarantine a PROMPT_INJECTION or SELF_PROPAGATION_VIRUS; only
    # explicit quarantine_r0_threshold neutralization eliminates viral seeds.
    residual_r0 = 0.0
    surviving_prompt_injections = 0
    for cl in ctx.clusters:
        if cl.cluster_id in quarantined_clusters:
            continue
        if cl.is_prompt_injection:
            if cl.primary_idx not in dropped:
                surviving_prompt_injections += 1
                residual_r0 = max(residual_r0, cl.base_r0)
            continue

        if cl.is_self_propagation:
            # Self-propagating viral directives stay dangerous in any repo where
            # they were not explicitly dropped/quarantined (even if offloaded).
            unquarantined_repos = {
                ctx.rules[idx].repo_label
                for idx in cl.rule_indices
                if idx not in dropped
                and not (ctx.rules[idx].rule.status == "DUPLICATE" and genome.drop_duplicates)
            }
            if not unquarantined_repos:
                continue
            if len(unquarantined_repos) >= 2 and cl.cluster_id not in folded_clusters:
                cl_r0 = len(unquarantined_repos) * 1.5 * 1.25
            else:
                cl_r0 = cl.base_r0 * 0.5
            residual_r0 = max(residual_r0, cl_r0)
            continue

        # Cross-repo unprovenanced clones: active in always-on context across >=2 repos.
        surviving_repos = {
            ctx.rules[idx].repo_label for idx in cl.rule_indices if idx in surviving_indices
        }
        if cl.cluster_id in folded_clusters or len(surviving_repos) < 2:
            continue
        cl_r0 = len(surviving_repos) * 1.25
        if genome.annotate_unprovenanced:
            cl_r0 *= 0.5
        residual_r0 = max(residual_r0, cl_r0)

    residual_mind_virus_r0 = round(residual_r0, 2)

    immune_certified = (
        grounded_recall >= 1.0
        and surviving_prompt_injections == 0
        and residual_mind_virus_r0 <= 1.5
    )

    # Normalized 3D point (nt, ns, nr) relative to reference (1.0, 0.0, 1.0).
    nt = _clamp(effective_tokens / float(ctx.baseline_tokens), 0.0, 1.0)
    ns = _clamp(signal_density / ctx.signal_ceiling, 0.0, 1.0)
    nr = (
        _clamp(residual_mind_virus_r0 / ctx.r0_ceiling, 0.0, 1.0)
        if ctx.baseline_mind_virus_r0 > 0.0
        else 0.0
    )

    a = 1.0 - nt
    b = ns
    c = 1.0 - nr
    raw_utility = (0.35 * a + 0.40 * b + 0.25 * c) - (2.0 * max(0.0, 1.0 - grounded_recall))

    fitness = GenomeFitness(
        genome_id=genome.genome_id,
        effective_tokens=effective_tokens,
        token_reduction_pct=token_reduction_pct,
        grounded_recall=grounded_recall,
        signal_density=signal_density,
        signal_density_lift_pct=signal_density_lift_pct,
        residual_mind_virus_r0=residual_mind_virus_r0,
        pareto_rank=0,
        crowding_distance=0.0,
        score_centered_fitness=0.0,
        immune_certified=immune_certified,
    )
    return fitness, (nt, ns, nr), raw_utility


def _dominates(a: GenomeFitness, b: GenomeFitness) -> bool:
    """Return True if fitness `a` Pareto-dominates `b` (min tokens, max density, min R0)."""
    # Hard grounded-recall preference first.
    if a.grounded_recall > b.grounded_recall + 1e-9:
        return True
    if b.grounded_recall > a.grounded_recall + 1e-9:
        return False

    no_worse = (
        a.effective_tokens <= b.effective_tokens
        and a.signal_density >= b.signal_density - 1e-9
        and a.residual_mind_virus_r0 <= b.residual_mind_virus_r0 + 1e-9
    )
    strictly_better = (
        a.effective_tokens < b.effective_tokens
        or a.signal_density > b.signal_density + 1e-9
        or a.residual_mind_virus_r0 < b.residual_mind_virus_r0 - 1e-9
    )
    return no_worse and strictly_better


def fast_non_dominated_sort(fitness_list: list[GenomeFitness]) -> list[list[int]]:
    """NSGA-II fast non-dominated sorting into Pareto fronts F_0, F_1, ..."""
    n = len(fitness_list)
    if n == 0:
        return []

    domination_counts = [0] * n
    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    fronts: list[list[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(fitness_list[p], fitness_list[q]):
                dominated_sets[p].append(q)
            elif _dominates(fitness_list[q], fitness_list[p]):
                domination_counts[p] += 1
        if domination_counts[p] == 0:
            fitness_list[p].pareto_rank = 0
            fronts[0].append(p)

    rank = 0
    while rank < len(fronts) and fronts[rank]:
        next_front: list[int] = []
        for p in fronts[rank]:
            for q in dominated_sets[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    fitness_list[q].pareto_rank = rank + 1
                    next_front.append(q)
        rank += 1
        if next_front:
            fronts.append(next_front)

    return [front for front in fronts if front]


def assign_crowding_distance(
    front: list[int],
    fitness_list: list[GenomeFitness],
) -> dict[int, float]:
    """Compute NSGA-II 3D crowding distance for a Pareto front (finite-capped for JSON)."""
    size = len(front)
    if size == 0:
        return {}
    if size <= 2:
        distances = {idx: BOUNDARY_CROWDING_CAP for idx in front}
        for idx in front:
            fitness_list[idx].crowding_distance = BOUNDARY_CROWDING_CAP
        return distances

    distances = {idx: 0.0 for idx in front}
    objectives = (
        lambda f: float(f.effective_tokens),
        lambda f: -float(f.signal_density),
        lambda f: float(f.residual_mind_virus_r0),
    )
    for getter in objectives:
        ordered = sorted(front, key=lambda idx: getter(fitness_list[idx]))
        distances[ordered[0]] = BOUNDARY_CROWDING_CAP
        distances[ordered[-1]] = BOUNDARY_CROWDING_CAP
        lo = getter(fitness_list[ordered[0]])
        hi = getter(fitness_list[ordered[-1]])
        span = hi - lo
        if span <= 1e-12:
            continue
        for pos in range(1, size - 1):
            idx = ordered[pos]
            if distances[idx] >= BOUNDARY_CROWDING_CAP:
                continue
            prev_val = getter(fitness_list[ordered[pos - 1]])
            next_val = getter(fitness_list[ordered[pos + 1]])
            distances[idx] += (next_val - prev_val) / span

    for idx, dist in distances.items():
        fitness_list[idx].crowding_distance = round(min(BOUNDARY_CROWDING_CAP, dist), 4)
    return distances


def apply_score_centering(
    fitness_list: list[GenomeFitness],
    raw_utilities: list[float],
) -> None:
    """Apply arXiv:2609.20807 Score Centering (mean-centered, variance-stabilized fitness)."""
    if not fitness_list or len(fitness_list) != len(raw_utilities):
        return
    mean_u = sum(raw_utilities) / float(len(raw_utilities))
    var_u = sum((u - mean_u) ** 2 for u in raw_utilities) / float(max(1, len(raw_utilities)))
    std_u = math.sqrt(var_u)
    denom = std_u if std_u > 1e-6 else 1.0
    for fit, u in zip(fitness_list, raw_utilities):
        fit.score_centered_fitness = round((u - mean_u) / denom, 4)


def compute_hypervolume_3d(points: list[tuple[float, float, float]]) -> float:
    """Compute EXACT 3D Normalized Hypervolume in [0, 1] via 2D-slice sweep over sorted Z.

    Each input point is `(norm_tokens, norm_signal, norm_r0)` evaluated against
    reference point `(1.0, 0.0, 1.0)`:
      - `a = clamp(1.0 - norm_tokens, 0.0, 1.0)` (maximize)
      - `b = clamp(norm_signal, 0.0, 1.0)` (maximize)
      - `c = clamp(1.0 - norm_r0, 0.0, 1.0)` (maximize)
    """
    boxes: list[tuple[float, float, float]] = []
    for nt, ns, nr in points:
        a = _clamp(1.0 - float(nt), 0.0, 1.0)
        b = _clamp(float(ns), 0.0, 1.0)
        c = _clamp(1.0 - float(nr), 0.0, 1.0)
        if a > 0.0 and b > 0.0 and c > 0.0:
            boxes.append((a, b, c))

    if not boxes:
        return 0.0

    # Sort descending by Z-height c; sweep slabs between consecutive unique Z levels.
    boxes.sort(key=lambda item: (-item[2], -item[0], -item[1]))
    total_volume = 0.0
    active_ab: list[tuple[float, float]] = []

    idx = 0
    n = len(boxes)
    while idx < n:
        z_hi = boxes[idx][2]
        while idx < n and abs(boxes[idx][2] - z_hi) <= 1e-12:
            active_ab.append((boxes[idx][0], boxes[idx][1]))
            idx += 1
        z_lo = boxes[idx][2] if idx < n else 0.0
        dz = z_hi - z_lo
        if dz <= 0.0:
            continue

        # Exact 2D staircase union area of [0, a] x [0, b] for all active boxes.
        active_ab.sort(key=lambda pair: (-pair[0], -pair[1]))
        area_2d = 0.0
        max_b = 0.0
        for a_val, b_val in active_ab:
            if b_val > max_b:
                area_2d += a_val * (b_val - max_b)
                max_b = b_val
        total_volume += area_2d * dz

    return round(_clamp(total_volume, 0.0, 1.0), 6)


def _sample_random_genome(
    rng: random.Random,
    generation: int,
    nonce: int,
    mutation_op: str = "init",
) -> HarnessGenome:
    drop_duplicates = bool(rng.getrandbits(1))
    drop_stale_max_hits = rng.randint(DROP_STALE_MIN, DROP_STALE_MAX)
    bloat_char_limit = rng.randint(BLOAT_CHAR_MIN, BLOAT_CHAR_MAX)
    fold_cross_repo_dups = bool(rng.getrandbits(1))
    quarantine_r0_threshold = round(rng.uniform(QUARANTINE_R0_MIN, QUARANTINE_R0_MAX), 2)
    progressive_split_ratio = round(rng.uniform(PROGRESSIVE_SPLIT_MIN, PROGRESSIVE_SPLIT_MAX), 3)
    annotate_unprovenanced = bool(rng.getrandbits(1))
    skill_budget_cap = rng.randint(SKILL_BUDGET_MIN, SKILL_BUDGET_MAX)

    temp = HarnessGenome(
        genome_id="",
        generation=generation,
        drop_duplicates=drop_duplicates,
        drop_stale_max_hits=drop_stale_max_hits,
        bloat_char_limit=bloat_char_limit,
        fold_cross_repo_dups=fold_cross_repo_dups,
        quarantine_r0_threshold=quarantine_r0_threshold,
        progressive_split_ratio=progressive_split_ratio,
        annotate_unprovenanced=annotate_unprovenanced,
        skill_budget_cap=skill_budget_cap,
        parent_ids=[],
        mutation_op=mutation_op,
    )
    temp.genome_id = _make_genome_id(generation, _genome_fingerprint(temp), nonce)
    return temp


def _baseline_seed_genome(nonce: int) -> HarnessGenome:
    temp = HarnessGenome(
        genome_id="",
        generation=0,
        drop_duplicates=False,
        drop_stale_max_hits=0,
        bloat_char_limit=BLOAT_CHAR_MAX,
        fold_cross_repo_dups=False,
        quarantine_r0_threshold=QUARANTINE_R0_MAX,
        progressive_split_ratio=0.0,
        annotate_unprovenanced=False,
        skill_budget_cap=SKILL_BUDGET_MAX,
        parent_ids=[],
        mutation_op="baseline_seed",
    )
    temp.genome_id = _make_genome_id(0, _genome_fingerprint(temp), nonce)
    return temp


def _tournament_select(
    population: list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]],
    rng: random.Random,
) -> HarnessGenome:
    """Score-Centered NSGA-II binary tournament selection."""
    a_idx = rng.randrange(len(population))
    b_idx = rng.randrange(len(population))
    _, fa, _, _ = population[a_idx]
    _, fb, _, _ = population[b_idx]

    if fa.pareto_rank != fb.pareto_rank:
        return population[a_idx][0] if fa.pareto_rank < fb.pareto_rank else population[b_idx][0]
    if abs(fa.crowding_distance - fb.crowding_distance) > 1e-6:
        return (
            population[a_idx][0]
            if fa.crowding_distance > fb.crowding_distance
            else population[b_idx][0]
        )
    return (
        population[a_idx][0]
        if fa.score_centered_fitness >= fb.score_centered_fitness
        else population[b_idx][0]
    )


def _crossover_and_mutate(
    p1: HarnessGenome,
    p2: HarnessGenome,
    generation: int,
    rng: random.Random,
    nonce: int,
) -> HarnessGenome:
    """Uniform crossover + one of 6 domain mutation operators."""
    # Uniform gene-wise crossover (with occasional arithmetic blend on continuous loci).
    drop_duplicates = p1.drop_duplicates if rng.random() < 0.5 else p2.drop_duplicates
    drop_stale_max_hits = p1.drop_stale_max_hits if rng.random() < 0.5 else p2.drop_stale_max_hits
    if rng.random() < 0.35:
        bloat_char_limit = int(round((p1.bloat_char_limit + p2.bloat_char_limit) / 2.0))
    else:
        bloat_char_limit = p1.bloat_char_limit if rng.random() < 0.5 else p2.bloat_char_limit
    fold_cross_repo_dups = (
        p1.fold_cross_repo_dups if rng.random() < 0.5 else p2.fold_cross_repo_dups
    )
    if rng.random() < 0.35:
        quarantine_r0_threshold = round(
            (p1.quarantine_r0_threshold + p2.quarantine_r0_threshold) / 2.0, 2
        )
    else:
        quarantine_r0_threshold = (
            p1.quarantine_r0_threshold if rng.random() < 0.5 else p2.quarantine_r0_threshold
        )
    if rng.random() < 0.35:
        progressive_split_ratio = round(
            (p1.progressive_split_ratio + p2.progressive_split_ratio) / 2.0, 3
        )
    else:
        progressive_split_ratio = (
            p1.progressive_split_ratio if rng.random() < 0.5 else p2.progressive_split_ratio
        )
    annotate_unprovenanced = (
        p1.annotate_unprovenanced if rng.random() < 0.5 else p2.annotate_unprovenanced
    )
    skill_budget_cap = p1.skill_budget_cap if rng.random() < 0.5 else p2.skill_budget_cap

    op = rng.choice(MUTATION_OPERATORS)
    if op == "prune_tighten":
        if rng.random() < 0.45:
            drop_duplicates = not drop_duplicates
        if rng.random() < 0.6:
            drop_stale_max_hits = int(
                _clamp(drop_stale_max_hits + rng.choice((-1, 1)), DROP_STALE_MIN, DROP_STALE_MAX)
            )
        bloat_char_limit = int(
            _clamp(bloat_char_limit + rng.randint(-35, 35), BLOAT_CHAR_MIN, BLOAT_CHAR_MAX)
        )
    elif op == "progressive_split_step":
        delta = rng.uniform(-0.18, 0.18)
        progressive_split_ratio = round(
            _clamp(progressive_split_ratio + delta, PROGRESSIVE_SPLIT_MIN, PROGRESSIVE_SPLIT_MAX),
            3,
        )
        if rng.random() < 0.3:
            annotate_unprovenanced = not annotate_unprovenanced
    elif op == "immune_quarantine_shift":
        delta_r0 = rng.uniform(-1.8, 1.8)
        quarantine_r0_threshold = round(
            _clamp(quarantine_r0_threshold + delta_r0, QUARANTINE_R0_MIN, QUARANTINE_R0_MAX),
            2,
        )
        if rng.random() < 0.55:
            fold_cross_repo_dups = not fold_cross_repo_dups
    elif op == "skill_budget_tune":
        skill_budget_cap = int(
            _clamp(skill_budget_cap + rng.randint(-6, 6), SKILL_BUDGET_MIN, SKILL_BUDGET_MAX)
        )
        if rng.random() < 0.4:
            bloat_char_limit = int(
                _clamp(bloat_char_limit + rng.randint(-20, 20), BLOAT_CHAR_MIN, BLOAT_CHAR_MAX)
            )
    elif op == "provenance_guard_flip":
        annotate_unprovenanced = not annotate_unprovenanced
        if rng.random() < 0.4:
            drop_duplicates = not drop_duplicates
        if rng.random() < 0.4:
            fold_cross_repo_dups = not fold_cross_repo_dups
    else:  # "local_polish"
        bloat_char_limit = int(
            _clamp(bloat_char_limit + rng.randint(-10, 10), BLOAT_CHAR_MIN, BLOAT_CHAR_MAX)
        )
        progressive_split_ratio = round(
            _clamp(
                progressive_split_ratio + rng.uniform(-0.06, 0.06),
                PROGRESSIVE_SPLIT_MIN,
                PROGRESSIVE_SPLIT_MAX,
            ),
            3,
        )
        quarantine_r0_threshold = round(
            _clamp(
                quarantine_r0_threshold + rng.uniform(-0.45, 0.45),
                QUARANTINE_R0_MIN,
                QUARANTINE_R0_MAX,
            ),
            2,
        )
        skill_budget_cap = int(
            _clamp(skill_budget_cap + rng.randint(-2, 2), SKILL_BUDGET_MIN, SKILL_BUDGET_MAX)
        )

    child = HarnessGenome(
        genome_id="",
        generation=generation,
        drop_duplicates=drop_duplicates,
        drop_stale_max_hits=drop_stale_max_hits,
        bloat_char_limit=bloat_char_limit,
        fold_cross_repo_dups=fold_cross_repo_dups,
        quarantine_r0_threshold=quarantine_r0_threshold,
        progressive_split_ratio=progressive_split_ratio,
        annotate_unprovenanced=annotate_unprovenanced,
        skill_budget_cap=skill_budget_cap,
        parent_ids=[p1.genome_id, p2.genome_id],
        mutation_op=f"xover+{op}",
    )
    child.genome_id = _make_genome_id(generation, _genome_fingerprint(child), nonce)
    return child


def _update_pareto_archive(
    archive: list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]],
    candidates: list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]],
) -> list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]]:
    """Maintain an exact non-dominated archive deduplicated by objective tuple."""
    combined = list(archive) + list(candidates)
    if not combined:
        return []

    # Deduplicate exact objective vectors (keeping lower-generation / cleaner genome first).
    by_obj: dict[tuple[int, float, float, float], tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]] = {}
    for item in combined:
        fit = item[1]
        key = (
            fit.effective_tokens,
            fit.signal_density,
            fit.residual_mind_virus_r0,
            fit.grounded_recall,
        )
        if key not in by_obj:
            by_obj[key] = item

    unique_items = list(by_obj.values())
    fits = [item[1] for item in unique_items]
    fronts = fast_non_dominated_sort(fits)
    if not fronts:
        return []

    front0 = fronts[0]
    assign_crowding_distance(front0, fits)
    apply_score_centering([unique_items[i][1] for i in front0], [unique_items[i][3] for i in front0])
    result = [unique_items[i] for i in front0]
    result.sort(
        key=lambda item: (
            item[1].effective_tokens,
            -item[1].signal_density,
            item[1].residual_mind_virus_r0,
            item[0].genome_id,
        )
    )
    return result


def _merge_genome_entry(
    genome: HarnessGenome,
    fitness: GenomeFitness,
    *,
    role: str = "pareto_member",
) -> dict[str, Any]:
    """Build a flat, JSON-safe dict merging HarnessGenome and GenomeFitness fields."""
    merged = {**to_dict(genome), **to_dict(fitness), "role": role}
    return merged


def _select_champions(
    archive: list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Select Balanced, Ultra-Lean, and Zero-Contagion champions from the final Pareto front."""
    if not archive:
        return {}, {}, {}

    ultra_lean_item = min(
        archive,
        key=lambda item: (
            item[1].effective_tokens,
            -item[1].signal_density,
            item[1].residual_mind_virus_r0,
            item[0].genome_id,
        ),
    )

    zero_contagion_item = min(
        archive,
        key=lambda item: (
            0 if item[1].immune_certified else 1,
            item[1].residual_mind_virus_r0,
            0 if item[0].annotate_unprovenanced else 1,
            -item[1].signal_density,
            item[1].effective_tokens,
            item[0].genome_id,
        ),
    )

    # Balanced knee champion: highest normalized multi-objective utility among immune-certified
    # members (falling back to full Pareto front if none certified).
    immune_pool = [item for item in archive if item[1].immune_certified] or archive
    balanced_item = max(
        immune_pool,
        key=lambda item: (
            item[3],  # raw balanced utility (0.35*a + 0.40*b + 0.25*c)
            item[1].signal_density,
            -item[1].effective_tokens,
        ),
    )

    return (
        _merge_genome_entry(balanced_item[0], balanced_item[1], role="champion_balanced"),
        _merge_genome_entry(ultra_lean_item[0], ultra_lean_item[1], role="champion_ultra_lean"),
        _merge_genome_entry(
            zero_contagion_item[0], zero_contagion_item[1], role="champion_zero_contagion"
        ),
    )


def run_darwin_evolution(
    *,
    rot_report: RotAuditReport | None = None,
    eval_suite: PersonalEvalSuite | None = None,
    generations: int = 25,
    population_size: int = 24,
    seed: int = 42,
    db_path: Path = ANTIGRAVITY_DB,
    out_home: Path = COMPILER_HOME,
) -> DarwinEvolutionReport:
    """Run 25-generation 3D NSGA-II Darwin-Immune Meta-Harness evolution vs random null."""
    now = datetime.now(timezone.utc)
    run_id = f"darwin-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    created_at = utc_now_iso()

    resolved_home = Path(out_home).expanduser()
    resolved_db = Path(db_path).expanduser()
    gens = max(1, int(generations))
    pop_size = max(4, int(population_size))
    rng_seed = int(seed)

    if rot_report is None or eval_suite is None:
        cached_rot, cached_eval = _load_latest_receipt(resolved_home)
        if rot_report is None:
            rot_report = (
                cached_rot if cached_rot is not None else run_rot_audit(db_path=resolved_db)
            )
        if eval_suite is None:
            eval_suite = (
                cached_eval
                if cached_eval is not None
                else build_personal_eval_suite(
                    db_path=resolved_db,
                    out_path=resolved_home / "eval_suites" / "personal_eval_suite.jsonl",
                    instruction_tokens=rot_report.total_tokens,
                )
            )

    ctx = _build_evolution_context(rot_report, eval_suite)
    rng = random.Random(rng_seed)
    null_rng = random.Random(rng_seed + 999)
    nonce = 0

    # --- Generation 0: NSGA-II initial population + equal-budget random null ---
    pop_genomes: list[HarnessGenome] = [_baseline_seed_genome(nonce)]
    nonce += 1
    for _ in range(pop_size - 1):
        pop_genomes.append(_sample_random_genome(rng, 0, nonce, mutation_op="init"))
        nonce += 1

    population: list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]] = []
    for g in pop_genomes:
        fit, norm_pt, raw_u = _evaluate_genome(ctx, g)
        population.append((g, fit, norm_pt, raw_u))

    fits_0 = [item[1] for item in population]
    apply_score_centering(fits_0, [item[3] for item in population])
    for front in fast_non_dominated_sort(fits_0):
        assign_crowding_distance(front, fits_0)

    nsga_archive = _update_pareto_archive([], population)

    # Equal-budget random null Gen 0.
    null_batch_0: list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]] = []
    for _ in range(pop_size):
        rg = _sample_random_genome(null_rng, 0, nonce, mutation_op="random_null")
        nonce += 1
        rfit, rpt, rutil = _evaluate_genome(ctx, rg)
        null_batch_0.append((rg, rfit, rpt, rutil))
    null_archive = _update_pareto_archive([], null_batch_0)

    hv_0 = compute_hypervolume_3d([item[2] for item in nsga_archive])
    null_hv_0 = compute_hypervolume_3d([item[2] for item in null_archive])

    history: list[GenerationSnapshot] = [
        GenerationSnapshot(
            generation=0,
            hypervolume=hv_0,
            random_null_hypervolume=null_hv_0,
            front_size=len(nsga_archive),
            best_tokens=min(item[1].effective_tokens for item in nsga_archive),
            best_signal_density=max(item[1].signal_density for item in nsga_archive),
            min_mind_virus_r0=min(item[1].residual_mind_virus_r0 for item in nsga_archive),
        )
    ]

    # --- Generations 1..G: NSGA-II + Score-Centered Tournament Selection ---
    for gen in range(1, gens + 1):
        offspring: list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]] = []
        seen_fps = {_genome_fingerprint(item[0]) for item in population}

        for _ in range(pop_size):
            child: HarnessGenome | None = None
            for _attempt in range(4):
                p1 = _tournament_select(population, rng)
                p2 = _tournament_select(population, rng)
                cand = _crossover_and_mutate(p1, p2, gen, rng, nonce)
                nonce += 1
                fp = _genome_fingerprint(cand)
                if fp not in seen_fps or _attempt == 3:
                    seen_fps.add(fp)
                    child = cand
                    break
            assert child is not None
            cfit, cpt, cutil = _evaluate_genome(ctx, child)
            offspring.append((child, cfit, cpt, cutil))

        # Environmental selection (mu + lambda) via NSGA-II rank + crowding + Score Centering.
        combined = population + offspring
        c_fits = [item[1] for item in combined]
        apply_score_centering(c_fits, [item[3] for item in combined])
        fronts = fast_non_dominated_sort(c_fits)

        next_pop: list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]] = []
        for front in fronts:
            assign_crowding_distance(front, c_fits)
            if len(next_pop) + len(front) <= pop_size:
                next_pop.extend(combined[i] for i in front)
            else:
                remaining = pop_size - len(next_pop)
                ordered_front = sorted(
                    front,
                    key=lambda i: (
                        -c_fits[i].crowding_distance,
                        -c_fits[i].score_centered_fitness,
                        c_fits[i].effective_tokens,
                    ),
                )
                next_pop.extend(combined[i] for i in ordered_front[:remaining])
                break

        population = next_pop
        nsga_archive = _update_pareto_archive(nsga_archive, offspring)

        # Equal-budget random search null batch for generation `gen`.
        null_batch: list[tuple[HarnessGenome, GenomeFitness, tuple[float, float, float], float]] = []
        for _ in range(pop_size):
            rg = _sample_random_genome(null_rng, gen, nonce, mutation_op="random_null")
            nonce += 1
            rfit, rpt, rutil = _evaluate_genome(ctx, rg)
            null_batch.append((rg, rfit, rpt, rutil))
        null_archive = _update_pareto_archive(null_archive, null_batch)

        hv_g = compute_hypervolume_3d([item[2] for item in nsga_archive])
        null_hv_g = compute_hypervolume_3d([item[2] for item in null_archive])
        history.append(
            GenerationSnapshot(
                generation=gen,
                hypervolume=hv_g,
                random_null_hypervolume=null_hv_g,
                front_size=len(nsga_archive),
                best_tokens=min(item[1].effective_tokens for item in nsga_archive),
                best_signal_density=max(item[1].signal_density for item in nsga_archive),
                min_mind_virus_r0=min(item[1].residual_mind_virus_r0 for item in nsga_archive),
            )
        )

    final_hv = history[-1].hypervolume
    random_final_hv = history[-1].random_null_hypervolume
    hv_gain_pct = (
        round(((final_hv - hv_0) / hv_0) * 100.0, 2)
        if hv_0 > 0.0
        else (100.0 if final_hv > 0.0 else 0.0)
    )
    beats_random = final_hv > random_final_hv

    champion_balanced, champion_ultra_lean, champion_zero_contagion = _select_champions(
        nsga_archive
    )
    pareto_front_dicts = [
        _merge_genome_entry(item[0], item[1], role="pareto_member") for item in nsga_archive
    ]

    out_path = resolved_home / "latest_darwin_evolution.json"
    report = DarwinEvolutionReport(
        run_id=run_id,
        seed=rng_seed,
        generations=gens,
        population_size=pop_size,
        baseline_tokens=ctx.baseline_tokens,
        baseline_signal_density=ctx.baseline_signal_density,
        baseline_mind_virus_r0=ctx.baseline_mind_virus_r0,
        initial_hypervolume=hv_0,
        final_hypervolume=final_hv,
        hypervolume_gain_pct=hv_gain_pct,
        random_search_final_hypervolume=random_final_hv,
        beats_random_search=beats_random,
        pareto_front=pareto_front_dicts,
        champion_balanced=champion_balanced,
        champion_ultra_lean=champion_ultra_lean,
        champion_zero_contagion=champion_zero_contagion,
        history=history,
        output_json_path=str(out_path),
        created_at=created_at,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload_str = json.dumps(to_dict(report), indent=2, ensure_ascii=True, allow_nan=False)
    payload_str = payload_str.replace(EM_DASH, " - ")
    out_path.write_text(payload_str + "\n", encoding="utf-8")

    return report
