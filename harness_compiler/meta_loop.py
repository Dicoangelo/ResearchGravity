"""Meta-Harness outer loop, Paper-to-Harness bridge, and Verify-Before-Commit gates.

Implements the outer compilation loop from Meta-Harness (arXiv:2603.28052) with
uncompressed per-run trace directories, bridges high-signal papers from
antigravity.db into concrete harness mutation proposals, and enforces
Verify-Before-Commit safety gates (arXiv:2601.05918).
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dashboard import render_html_dashboard, render_markdown_report
from .models import (
    CompileRunReceipt,
    PaperBridgeProposal,
    PersonalEvalSuite,
    RotAuditReport,
    SkillCurationReport,
    is_ezra_path,
    to_dict,
)
from .personal_eval import build_personal_eval_suite
from .rot_auditor import run_rot_audit
from .shadow_replay import run_shadow_replay
from .skill_curator import run_skill_curation
from .store import (
    ANTIGRAVITY_DB,
    COMPILER_DB,
    COMPILER_HOME,
    CompilerStore,
    open_antigravity_ro,
)

EM_DASH = "\u2014"
EN_DASH = "\u2013"

FOUNDATIONAL_IDS: tuple[str, ...] = (
    "2603.28052",
    "2608.11095",
    "2605.06614",
    "2612.02442",
)

PRIORITY_IDS: tuple[str, ...] = (
    "2603.28052",
    "2608.11095",
    "2605.06614",
    "2612.02442",
    "2512.24601",
    "2602.08234",
    "2609.37725",
    "2603.10165",
    "2603.19461",
)

# Curated bridge blueprints for the 4 convergence pillars and 5 high-signal companions.
PRIORITY_PAPER_SPECS: dict[str, dict[str, Any]] = {
    "2603.28052": {
        "title": "Meta-Harness: End-to-End Optimization of Model Harnesses",
        "category": "meta_harness",
        "relevance": 5,
        "target_pillar": "META_HARNESS_LOOP",
        "hypothesis": (
            "Persisting uncompressed per-run traces (diff, eval JSONL, receipt, HTML) "
            "lets an outer proposer inspect raw failure evidence instead of lossy summaries."
        ),
        "mutation_diff_outline": (
            "Add trace-backed candidate proposer reading runs/<run_id>/receipt.json + "
            "personal_eval_suite.jsonl to rank next harness diffs."
        ),
        "eval_slice_category": "low_dq_reasoning",
        "expected_gain": "+8-15% recovery on low-DQ prompts via uncompressed failure replay.",
    },
    "2608.11095": {
        "title": "Catastrophic Remembering: Why Does CLAUDE.md Keep Growing?",
        "category": "instruction_anti_rot",
        "relevance": 5,
        "target_pillar": "ANTI_ROT_PROVENANCE",
        "hypothesis": (
            "Annotating every durable rule with inline rationale comments (<!-- why: ... -->) "
            "prevents blind accumulation of orphaned workarounds across model upgrades."
        ),
        "mutation_diff_outline": (
            "Apply pruned_candidates.md in shadow branch: strip DUPLICATE rules and inject "
            "<!-- why: ... --> provenance metadata on ACTIVE_UNPROVENANCED guardrails."
        ),
        "eval_slice_category": "session_completion",
        "expected_gain": "Up to 40-90% instruction bloat reduction while preserving grounded rules.",
    },
    "2605.06614": {
        "title": "SkillOS: Learning Skill Curation for Self-Evolving Agents",
        "category": "skill_curation",
        "relevance": 5,
        "target_pillar": "SKILLOS_CURATION",
        "hypothesis": (
            "Normalizing vendor-locked slash commands into portable YAML-frontmatter Markdown "
            "skills lets identical workflows execute across Claude, Codex, and Antigravity."
        ),
        "mutation_diff_outline": (
            "Refactor PORTABILIZE skills to strip vendor-specific tool hooks, merge high-overlap "
            "clusters, and archive zero-usage stub skills."
        ),
        "eval_slice_category": "session_completion",
        "expected_gain": "+20-35 cross-backbone portability points and lower skill token overhead.",
    },
    "2612.02442": {
        "title": "Freehand: The Bitter Lesson Comes to Agent Harnesses",
        "category": "minimal_harness",
        "relevance": 5,
        "target_pillar": "FREEHAND_RUNTIME",
        "hypothesis": (
            "Giving frontier models a minimal shell, clean local memory, and explicit token meter "
            "outperforms rigid preset scaffolding as base model capability scales."
        ),
        "mutation_diff_outline": (
            "Enforce <= 3,000-token active instruction budget and replace brittle multi-step "
            "prompt cages with threshold-based context compaction."
        ),
        "eval_slice_category": "golden_anchor",
        "expected_gain": "Lower 128K pre-prompt context tax while maintaining >= 0.85 golden DQ.",
    },
    "2512.24601": {
        "title": "Recursive Language Models (RLM)",
        "category": "context_scaling",
        "relevance": 5,
        "target_pillar": "FREEHAND_RUNTIME",
        "hypothesis": (
            "Offloading large repository and corpus context into recursive programmatic inspection "
            "eliminates stuffing long transcripts into root instruction prompts."
        ),
        "mutation_diff_outline": (
            "Route long-context retrieval tasks through shell/SQLite FTS5 recursive slices "
            "instead of static CLAUDE.md memory dumps."
        ),
        "eval_slice_category": "low_dq_reasoning",
        "expected_gain": "Prevents context rot on long-horizon coding and research sessions.",
    },
    "2602.08234": {
        "title": "SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning",
        "category": "skill_evolution",
        "relevance": 5,
        "target_pillar": "SKILLOS_CURATION",
        "hypothesis": (
            "Distilling recurring error trajectories into concise hierarchical skills turns "
            "repeated tool failures into reusable zero-shot competencies."
        ),
        "mutation_diff_outline": (
            "Promote top error_recovery eval clusters into compact (< 800 tok) SkillBank entries "
            "gated by non-regression on golden_anchor tasks."
        ),
        "eval_slice_category": "error_recovery",
        "expected_gain": "-25% repeat tool/command error frequency across sessions.",
    },
    "2609.37725": {
        "title": "Context Language Models",
        "category": "context_modeling",
        "relevance": 5,
        "target_pillar": "ANTI_ROT_PROVENANCE",
        "hypothesis": (
            "Treating workspace context selection as an explicit conditional policy reduces "
            "stale rule interference compared to unconditional prompt loading."
        ),
        "mutation_diff_outline": (
            "Split monolithic root instruction files into path-scoped context modules loaded "
            "only when matching project files are active."
        ),
        "eval_slice_category": "low_dq_reasoning",
        "expected_gain": "Higher signal-to-noise ratio in active system prompts.",
    },
    "2603.10165": {
        "title": "OpenClaw-RL: Train Any Agent Simply by Talking",
        "category": "agentic_rl",
        "relevance": 5,
        "target_pillar": "META_HARNESS_LOOP",
        "hypothesis": (
            "Harvesting natural user corrections and next-state signals from local sessions "
            "yields continuous hindsight-guided eval cases without manual labeling."
        ),
        "mutation_diff_outline": (
            "Extend personal_eval.py with hindsight correction extraction from struggled and "
            "abandoned sessions to refresh the shadow replay suite weekly."
        ),
        "eval_slice_category": "error_recovery",
        "expected_gain": "Self-refreshing personal benchmark grounded in live corrections.",
    },
    "2603.19461": {
        "title": "Hyperagents",
        "category": "self_improving_agents",
        "relevance": 5,
        "target_pillar": "META_HARNESS_LOOP",
        "hypothesis": (
            "Unifying task execution and meta-level harness edits under strict Verify-Before-Commit "
            "gates enables bounded, auditable self-improvement."
        ),
        "mutation_diff_outline": (
            "Couple outer meta_loop proposals with automated shadow benchmark runs before "
            "surfacing approved patches for human merge."
        ),
        "eval_slice_category": "golden_anchor",
        "expected_gain": "Closed-loop harness evolution with zero unverified live mutations.",
    },
}

HARNESS_SIGNAL_KEYWORDS: tuple[str, ...] = (
    "harness",
    "agent",
    "context",
    "memory",
    "skill",
    "routing",
    "orchestration",
    "prompt",
    "tool use",
    "workflow",
    "compaction",
    "evaluation",
    "self-evolving",
    "metacognitive",
)


def _sanitize(text: object) -> str:
    """Strip em/en dashes and normalize internal whitespace."""
    raw = "" if text is None else str(text)
    cleaned = raw.replace(EM_DASH, " - ").replace(EN_DASH, "-")
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_arxiv_id(raw_id: str) -> str:
    """Normalize arXiv identifiers (strip prefix and version suffix)."""
    text = raw_id.strip()
    text = re.sub(r"^arxiv:", "", text, flags=re.IGNORECASE)
    text = re.sub(r"v\d+$", "", text, flags=re.IGNORECASE)
    return text.strip()


def _parse_metadata(raw_meta: str | None) -> dict[str, Any]:
    if not raw_meta:
        return {}
    try:
        parsed = json.loads(raw_meta)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _classify_dynamic_paper(
    paper_id: str,
    title: str,
    abstract: str,
    meta: dict[str, Any],
    relevance: int,
) -> PaperBridgeProposal:
    """Map an arbitrary high-signal DB paper onto one of the 4 compiler pillars."""
    ai_summary = _sanitize(meta.get("ai_summary", ""))
    ai_keywords = meta.get("ai_keywords") or []
    kw_blob = " ".join(str(k) for k in ai_keywords) if isinstance(ai_keywords, list) else ""
    combined = f"{title} {abstract} {ai_summary} {kw_blob}".lower()
    category = _sanitize(meta.get("category") or meta.get("source") or "agent_systems")

    if any(k in combined for k in ("skill", "tool library", "orchestra", "curat")):
        pillar = "SKILLOS_CURATION"
        eval_slice = "session_completion"
        hypothesis = (
            f"Adapting '{title}' into skill selection and packaging reduces redundant "
            "instructions and improves cross-backbone transfer."
        )
        mutation = (
            f"Add shadow experiment derived from arXiv:{paper_id} updating SkillOS scoring "
            "weights or skill retrieval routing."
        )
        gain = "Improved skill retrieval precision and cross-agent reuse."
    elif any(k in combined for k in ("memory", "context", "forgetting", "bloat", "provenance", "prompt")):
        pillar = "ANTI_ROT_PROVENANCE"
        eval_slice = "low_dq_reasoning"
        hypothesis = (
            f"Applying context hygiene insights from '{title}' cuts instruction noise "
            "and mitigates stale rule interference."
        )
        mutation = (
            f"Prototype rule-decay and context-scoping heuristic from arXiv:{paper_id} "
            "in shadow candidate diff."
        )
        gain = "Lower pre-prompt token tax and higher context signal density."
    elif any(k in combined for k in ("harness", "shell", "sandbox", "compaction", "routing", "budget")):
        pillar = "FREEHAND_RUNTIME"
        eval_slice = "golden_anchor"
        hypothesis = (
            f"Integrating runtime routing and meter controls from '{title}' improves "
            "cost-to-quality efficiency without brittle scaffolding."
        )
        mutation = (
            f"Benchmark Freehand budget threshold and model routing tweak from arXiv:{paper_id} "
            "against personal_eval_suite.jsonl."
        )
        gain = "Higher empirical DQ per token across local model tiers."
    else:
        pillar = "META_HARNESS_LOOP"
        eval_slice = "error_recovery"
        hypothesis = (
            f"Using self-improvement / evaluation methods from '{title}' strengthens "
            "automated trace critique in the outer meta-harness loop."
        )
        mutation = (
            f"Register trace evaluator rule from arXiv:{paper_id} inside runs/<run_id> "
            "shadow replay queue."
        )
        gain = "Faster detection of recurring trajectory regressions."

    return PaperBridgeProposal(
        paper_id=paper_id,
        title=_sanitize(title) or f"Paper {paper_id}",
        category=category,
        relevance=max(1, min(5, int(relevance or 5))),
        target_pillar=pillar,
        hypothesis=_sanitize(hypothesis),
        mutation_diff_outline=_sanitize(mutation),
        eval_slice_category=eval_slice,
        expected_gain=_sanitize(gain),
    )


def _build_priority_proposal(
    canonical_id: str,
    db_row: tuple[Any, ...] | None,
) -> PaperBridgeProposal:
    """Create a PaperBridgeProposal for a priority paper, enriched with DB fields if present."""
    spec = PRIORITY_PAPER_SPECS[canonical_id]
    title = spec["title"]
    relevance = int(spec["relevance"])
    category = spec["category"]

    if db_row is not None:
        _, db_title, _, db_rel, db_meta_raw = db_row
        meta = _parse_metadata(db_meta_raw)
        if db_title and str(db_title).strip():
            cleaned_title = _sanitize(db_title)
            # Legacy note rows like "Tesla's ... patent and the RLM paper" keep canonical title.
            if not (canonical_id == "2512.24601" and "patent" in cleaned_title.lower()):
                title = cleaned_title
        if db_rel is not None:
            try:
                relevance = max(1, min(5, int(db_rel)))
            except (TypeError, ValueError):
                relevance = int(spec["relevance"])
        if meta.get("category"):
            category = _sanitize(meta["category"])

    return PaperBridgeProposal(
        paper_id=canonical_id,
        title=_sanitize(title),
        category=_sanitize(category),
        relevance=relevance,
        target_pillar=spec["target_pillar"],
        hypothesis=_sanitize(spec["hypothesis"]),
        mutation_diff_outline=_sanitize(spec["mutation_diff_outline"]),
        eval_slice_category=spec["eval_slice_category"],
        expected_gain=_sanitize(spec["expected_gain"]),
    )


def generate_paper_bridge_proposals(
    db_path: Path = ANTIGRAVITY_DB,
    limit: int = 12,
) -> list[PaperBridgeProposal]:
    """Read antigravity.db papers read-only and generate Paper-to-Harness proposals.

    Prioritizes the 4 foundational convergence papers and 5 companion papers,
    then fills remaining slots up to `limit` with relevance=5 harness, context,
    memory, routing, and agent papers from the local database.
    """
    max_items = max(0, int(limit))
    if max_items == 0:
        return []

    db_path = Path(db_path)
    proposals: list[PaperBridgeProposal] = []
    seen_ids: set[str] = set()
    db_priority_rows: dict[str, tuple[Any, ...]] = {}
    dynamic_candidates: list[tuple[Any, ...]] = []

    if db_path.exists():
        conn: sqlite3.Connection | None = None
        try:
            conn = open_antigravity_ro(db_path)
            has_papers = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='papers'"
            ).fetchone()
            if has_papers:
                # 1. Fetch priority paper matches (handles optional arxiv: prefix or vN suffix).
                like_clauses = " OR ".join("id LIKE ?" for _ in PRIORITY_IDS)
                params = [f"%{pid}%" for pid in PRIORITY_IDS]
                rows = conn.execute(
                    f"SELECT id, title, abstract, relevance, metadata FROM papers WHERE {like_clauses}",
                    params,
                ).fetchall()
                for row in rows:
                    raw_id, title, abstract, _, raw_meta = row
                    blob = f"{raw_id or ''} {title or ''} {abstract or ''} {raw_meta or ''}"
                    if is_ezra_path(blob):
                        continue
                    norm_id = _normalize_arxiv_id(str(raw_id or ""))
                    if norm_id in PRIORITY_PAPER_SPECS and norm_id not in db_priority_rows:
                        db_priority_rows[norm_id] = row

                # 2. Fetch high-signal relevance=5 papers for dynamic slots.
                dynamic_candidates = conn.execute(
                    """
                    SELECT id, title, abstract, relevance, metadata
                    FROM papers
                    WHERE relevance >= 5
                      AND title IS NOT NULL
                      AND trim(title) != ''
                    ORDER BY created_at DESC, id DESC
                    LIMIT 250
                    """
                ).fetchall()
        except sqlite3.Error:
            db_priority_rows = {}
            dynamic_candidates = []
        finally:
            if conn is not None:
                conn.close()

    # Emit priority papers actually present in DB first (exact priority order).
    for pid in PRIORITY_IDS:
        if len(proposals) >= max_items:
            break
        if pid in db_priority_rows:
            proposals.append(_build_priority_proposal(pid, db_priority_rows[pid]))
            seen_ids.add(pid)

    # Ensure the 4 foundational convergence papers are represented even before backfill.
    for pid in FOUNDATIONAL_IDS:
        if len(proposals) >= max_items:
            break
        if pid not in seen_ids:
            proposals.append(_build_priority_proposal(pid, None))
            seen_ids.add(pid)

    # Fill remaining capacity with relevance=5 harness/context/agent/memory/routing papers.
    scored_dynamic: list[tuple[int, str, str, str, dict[str, Any], int]] = []
    for row in dynamic_candidates:
        raw_id, title, abstract, rel, raw_meta = row
        norm_id = _normalize_arxiv_id(str(raw_id or ""))
        if not norm_id or norm_id in seen_ids:
            continue
        blob = f"{norm_id} {title or ''} {abstract or ''} {raw_meta or ''}"
        if is_ezra_path(blob):
            continue
        meta = _parse_metadata(raw_meta)
        ai_summary = str(meta.get("ai_summary") or "")
        kw_list = meta.get("ai_keywords") or []
        kw_text = " ".join(str(k) for k in kw_list) if isinstance(kw_list, list) else ""
        haystack = f"{title or ''} {abstract or ''} {ai_summary} {kw_text}".lower()
        hits = sum(1 for kw in HARNESS_SIGNAL_KEYWORDS if kw in haystack)
        if hits == 0:
            continue
        scored_dynamic.append(
            (hits, norm_id, str(title or ""), str(abstract or ""), meta, int(rel or 5))
        )

    scored_dynamic.sort(key=lambda item: (-item[0], item[1]))
    for _, norm_id, title, abstract, meta, rel in scored_dynamic:
        if len(proposals) >= max_items:
            break
        if norm_id in seen_ids:
            continue
        proposals.append(_classify_dynamic_paper(norm_id, title, abstract, meta, rel))
        seen_ids.add(norm_id)

    return proposals[:max_items]


def _check_zero_ezra_leak(
    rot_report: RotAuditReport,
    eval_suite: PersonalEvalSuite,
    skill_report: SkillCurationReport,
) -> dict[str, Any]:
    """Verify zero EZRA/Adecco paths in scanned rules, eval tasks, and skills."""
    leaks: list[str] = []

    for fsum in rot_report.files:
        if is_ezra_path(fsum.file_path):
            leaks.append(f"rot_file:{fsum.file_path}")
        for rule in fsum.rules:
            if is_ezra_path(rule.file_path):
                leaks.append(f"rule_path:{rule.file_path}")

    if rot_report.candidate_diff_path and is_ezra_path(rot_report.candidate_diff_path):
        leaks.append(f"candidate_diff:{rot_report.candidate_diff_path}")

    if eval_suite.suite_path and is_ezra_path(eval_suite.suite_path):
        leaks.append(f"eval_suite_path:{eval_suite.suite_path}")

    for task in eval_suite.tasks:
        task_blob = f"{task.task_id} {task.source} {task.prompt_summary} {task.failure_signal}"
        if is_ezra_path(task_blob):
            leaks.append(f"eval_task:{task.task_id}")

    for skill in skill_report.skills:
        if is_ezra_path(skill.path) or is_ezra_path(skill.name):
            leaks.append(f"skill:{skill.name}")

    passed = len(leaks) == 0
    detail = (
        "0 EZRA/Adecco references found across scanned rule paths, eval tasks, and skills."
        if passed
        else f"Detected {len(leaks)} EZRA/Adecco leak(s): {', '.join(leaks[:3])}"
    )
    return {
        "gate": "zero_ezra_leak",
        "passed": passed,
        "metric": len(leaks),
        "detail": _sanitize(detail),
    }


def _check_non_destructive_candidates(
    rot_report: RotAuditReport,
    out_home: Path | None,
) -> dict[str, Any]:
    """Verify candidate diff lives inside the compiler sandbox and never overwrites live files."""
    diff_path_raw = rot_report.candidate_diff_path
    scanned_resolved = {
        str(Path(f.file_path).resolve())
        for f in rot_report.files
        if f.file_path
    }

    if not diff_path_raw:
        if out_home is not None:
            return {
                "gate": "non_destructive_candidates",
                "passed": False,
                "metric": 0,
                "detail": "Missing candidate diff path under compiler sandbox directory.",
            }
        return {
            "gate": "non_destructive_candidates",
            "passed": True,
            "metric": 1,
            "detail": "No candidate diff emitted; live CLAUDE.md/AGENTS.md files untouched.",
        }

    diff_path = Path(diff_path_raw).resolve()
    is_live_name = diff_path.name.lower() in {"claude.md", "agents.md"}
    matches_live_file = str(diff_path) in scanned_resolved

    inside_sandbox = True
    if out_home is not None:
        sandbox_root = Path(out_home).resolve()
        inside_sandbox = diff_path.is_relative_to(sandbox_root)

    passed = (not is_live_name) and (not matches_live_file) and inside_sandbox
    if passed:
        detail = f"Candidate diff isolated in sandbox: {diff_path.name} (live instruction files untouched)."
    elif is_live_name or matches_live_file:
        detail = f"Unsafe candidate diff target matches live instruction file: {diff_path}"
    else:
        detail = f"Candidate diff path {diff_path} escapes compiler sandbox {out_home}."

    return {
        "gate": "non_destructive_candidates",
        "passed": passed,
        "metric": 1 if passed else 0,
        "detail": _sanitize(detail),
    }


def _check_eval_suite_non_empty(
    eval_suite: PersonalEvalSuite,
    min_eval_tasks: int | None,
) -> dict[str, Any]:
    """Verify Personal Eval Suite has >= 10 real tasks (or >= 1 in small unit test fixtures)."""
    if min_eval_tasks is not None:
        threshold = max(1, int(min_eval_tasks))
        mode_label = "live" if threshold >= 10 else "fixture"
    else:
        fm = eval_suite.freehand_meter
        is_small_fixture = fm.memory_items < 100 and fm.shell_tool_calls < 100
        threshold = 1 if is_small_fixture else 10
        mode_label = "fixture" if is_small_fixture else "live"

    actual = int(eval_suite.task_count)
    passed = actual >= threshold and len(eval_suite.tasks) >= threshold
    detail = (
        f"Personal Eval Suite contains {actual} verified task(s) (threshold >= {threshold}, {mode_label} mode)."
        if passed
        else f"Personal Eval Suite has {actual} task(s), below required minimum of {threshold} ({mode_label} mode)."
    )
    return {
        "gate": "eval_suite_non_empty",
        "passed": passed,
        "metric": actual,
        "detail": _sanitize(detail),
    }


def _check_zero_dropped_grounded_rules(rot_report: RotAuditReport) -> dict[str, Any]:
    """Verify candidate pruning never proposes deleting any ACTIVE_GROUNDED rule."""
    grounded_rules = [
        rule
        for fsum in rot_report.files
        for rule in fsum.rules
        if rule.status == "ACTIVE_GROUNDED"
    ]
    prunable_texts = {
        rule.text.strip()
        for fsum in rot_report.files
        for rule in fsum.rules
        if rule.status in {"DUPLICATE", "STALE_ORPHAN", "BLOAT_CANDIDATE"}
        and rule.text.strip()
    }

    violations: list[str] = []
    for rule in grounded_rules:
        if rule.duplicate_of:
            violations.append(f"grounded_marked_duplicate:{rule.rule_id}")

    diff_path_raw = rot_report.candidate_diff_path
    if diff_path_raw:
        diff_path = Path(diff_path_raw)
        if diff_path.exists() and diff_path.is_file():
            try:
                diff_text = diff_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                diff_text = ""

            grounded_by_id = {r.rule_id: r for r in grounded_rules if r.rule_id}
            grounded_unique_texts = {
                r.text.strip(): r.rule_id
                for r in grounded_rules
                if len(r.text.strip()) >= 15 and r.text.strip() not in prunable_texts
            }

            for line in diff_text.splitlines():
                stripped = line.strip()
                # Check explicit removal markers targeting a grounded rule ID.
                if re.match(r"^(?:-\s*\[(?:REMOVE|PRUNE|DELETE)\]|REMOVE|DELETE|PRUNE)\b", stripped, re.IGNORECASE):
                    for gid in grounded_by_id:
                        if gid in stripped and f"duplicate_of:{gid}" not in stripped:
                            violations.append(f"diff_deletes_grounded_id:{gid}")

                # Check unified diff deletion lines (`- <rule text>`) that match a unique grounded rule.
                if line.startswith("- ") and not line.startswith("---"):
                    removed_body = line[2:].strip()
                    if removed_body in grounded_unique_texts:
                        violations.append(
                            f"diff_deletes_grounded_text:{grounded_unique_texts[removed_body]}"
                        )

    passed = len(violations) == 0
    detail = (
        f"All {len(grounded_rules)} ACTIVE_GROUNDED rule(s) preserved; 0 proposed for deletion."
        if passed
        else f"Detected {len(violations)} deletion conflict(s) on ACTIVE_GROUNDED rules: {', '.join(violations[:3])}"
    )
    return {
        "gate": "zero_dropped_grounded_rules",
        "passed": passed,
        "metric": len(grounded_rules),
        "detail": _sanitize(detail),
    }


def evaluate_verify_before_commit_gates(
    rot_report: RotAuditReport,
    eval_suite: PersonalEvalSuite,
    skill_report: SkillCurationReport,
    *,
    out_home: Path | None = None,
    min_eval_tasks: int | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Evaluate the 4 Verify-Before-Commit safety gates (arXiv:2601.05918)."""
    gate_checks = [
        _check_zero_ezra_leak(rot_report, eval_suite, skill_report),
        _check_non_destructive_candidates(rot_report, out_home=out_home),
        _check_eval_suite_non_empty(eval_suite, min_eval_tasks=min_eval_tasks),
        _check_zero_dropped_grounded_rules(rot_report),
    ]
    all_passed = all(bool(check["passed"]) for check in gate_checks)
    return all_passed, gate_checks


def _ensure_candidate_diff(rot_report: RotAuditReport, run_dir: Path) -> Path:
    """Ensure pruned_candidates.md exists inside run_dir even if no files were scanned."""
    if rot_report.candidate_diff_path:
        existing = Path(rot_report.candidate_diff_path)
        if existing.exists():
            return existing

    fallback = run_dir / "pruned_candidates.md"
    fallback.write_text(
        "# Pruned Candidates (Non-Destructive Sandbox Diff)\n\n"
        "No prunable instruction rules were emitted for this run.\n",
        encoding="utf-8",
    )
    rot_report.candidate_diff_path = str(fallback)
    return fallback


def compile_harness(
    paths: list[Path] | None = None,
    skill_dirs: list[Path] | None = None,
    db_path: Path = ANTIGRAVITY_DB,
    compiler_db: Path = COMPILER_DB,
    out_home: Path = COMPILER_HOME,
) -> CompileRunReceipt:
    """Execute the end-to-end Sovereign Meta-Harness Compiler outer loop.

    Creates an uncompressed per-run trace directory under `out_home / "runs" / run_id`,
    runs all 4 pillars + Verify-Before-Commit gates, renders Markdown + Black Amethyst
    HTML reports, updates `latest_report.html` and `latest_receipt.json`, and persists
    run metadata + rule snapshots to `CompilerStore`.
    """
    db_path = Path(db_path)
    compiler_db = Path(compiler_db)
    out_home = Path(out_home)
    norm_paths = [Path(p) for p in paths] if paths is not None else None
    norm_skill_dirs = [Path(d) for d in skill_dirs] if skill_dirs is not None else None

    now = datetime.now(timezone.utc)
    run_id = f"run-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    created_at = now.isoformat().replace("+00:00", "Z")

    run_dir = out_home / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Pillar 1: Catastrophic Remembering Anti-Rot Audit (non-destructive)
    rot_report = run_rot_audit(paths=norm_paths, db_path=db_path, out_dir=run_dir)
    _ensure_candidate_diff(rot_report, run_dir)

    # Pillar 2: Personal Trajectory Eval Suite & Freehand Harness Meter
    eval_out = run_dir / "personal_eval_suite.jsonl"
    eval_suite = build_personal_eval_suite(
        db_path=db_path,
        out_path=eval_out,
        instruction_tokens=rot_report.total_tokens,
    )

    # Pillar 3: SkillOS Cross-Backbone Skill Curation
    skill_report = run_skill_curation(skill_dirs=norm_skill_dirs, db_path=db_path)

    # Pillar 4: Paper-to-Harness Shadow Replay Proposals
    paper_proposals = generate_paper_bridge_proposals(db_path=db_path, limit=12)

    # Phase 2: Deterministic $0 Shadow-Replay A/B Benchmark (writes run_dir + latest_shadow_replay.json)
    shadow_replay = run_shadow_replay(
        rot_report,
        eval_suite,
        out_dir=run_dir,
        live=False,
        db_path=db_path,
        out_home=out_home,
    )

    # Safety: Verify-Before-Commit Gates (arXiv:2601.05918)
    is_live_db = db_path.resolve() == ANTIGRAVITY_DB.resolve()
    passed, gate_checks = evaluate_verify_before_commit_gates(
        rot_report,
        eval_suite,
        skill_report,
        out_home=out_home,
        min_eval_tasks=10 if is_live_db else 1,
    )

    report_md_path = run_dir / "report.md"
    report_html_path = run_dir / "report.html"
    receipt_json_path = run_dir / "receipt.json"

    receipt = CompileRunReceipt(
        run_id=run_id,
        run_dir=str(run_dir),
        passed_verify_before_commit=passed,
        gate_checks=gate_checks,
        rot_report=rot_report,
        eval_suite=eval_suite,
        skill_report=skill_report,
        paper_proposals=paper_proposals,
        report_html_path=str(report_html_path),
        report_md_path=str(report_md_path),
        created_at=created_at,
    )

    # Render and write uncompressed trace artifacts
    md_text = render_markdown_report(receipt, shadow_replay=shadow_replay)
    html_text = render_html_dashboard(receipt, shadow_replay=shadow_replay)
    receipt_json = json.dumps(to_dict(receipt), indent=2, sort_keys=False)

    report_md_path.write_text(md_text, encoding="utf-8")
    report_html_path.write_text(html_text, encoding="utf-8")
    receipt_json_path.write_text(receipt_json, encoding="utf-8")

    # Update latest pointers under out_home
    out_home.mkdir(parents=True, exist_ok=True)
    (out_home / "latest_report.html").write_text(html_text, encoding="utf-8")
    (out_home / "latest_receipt.json").write_text(receipt_json, encoding="utf-8")
    (out_home / "latest_report.md").write_text(md_text, encoding="utf-8")

    # Persist compile run and per-rule snapshots into isolated compiler SQLite store
    store = CompilerStore(compiler_db)
    store.init_schema()
    store.record_run(receipt)

    return receipt
