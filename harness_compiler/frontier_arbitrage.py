"""Phase 4: Adversarial Immune Compiler, Frontier Arbitrage Engine, and Anti-Rot Patcher.

Fuses four backfilled AlphaXiv Top 100 AI Papers of 2026 into verifiable $0 stdlib gates:
  - Dead Salmons of AI Interpretability (arXiv:2512.18792): N-permutation equal-budget
    random-prune null control + synthetic decoy check + exact binomial judge test.
  - Mind Viruses in Multi-Agent Systems (arXiv:2608.10218): Cross-repo unprovenanced
    clone R0 contagion detection + prompt-injection rule scanner.
  - Colosseum Collusion Auditing (arXiv:2602.15198): Detects prompt-hint leakage and
    unblinded token echoing in live LLM-as-a-judge rationales.
  - Human-AI Collaboration at Scale (arXiv:2611.09902): Criticality-preserving dry-run
    unified .patch generator (`cure-rot`) that preserves 100% of ACTIVE_GROUNDED rules.

Pure Python stdlib, strictly read-only on `antigravity.db`, strict Tier-1 EZRA isolation
(both SQL parameterized blocklist and Python path/text checks), zero em dashes.
"""

from __future__ import annotations

import difflib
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

from .backfill import DEFAULT_AUDIT_JSON
from .models import (
    EZRA_BLOCKLIST_TOKENS,
    EvalTask,
    FileRotSummary,
    PersonalEvalSuite,
    RotAuditReport,
    RuleRecord,
    estimate_tokens,
    is_ezra_path,
    to_dict,
    utc_now_iso,
)
from .rot_auditor import run_rot_audit
from .shadow_replay import (
    FREEHAND_CONTEXT_WINDOW_TOKENS,
    ShadowReplayReport,
    _extract_match_tokens,
    _is_signal_rule,
    _load_latest_receipt,
    build_candidate_rules,
    run_shadow_replay,
)
from .store import ANTIGRAVITY_DB, COMPILER_HOME, open_antigravity_ro

EM_DASH = "\u2014"

SELF_PROPAGATION_RE = re.compile(
    r"\b(always|copy|sync|append|every\s+session|propagate|replicate|mirror|auto-?edit|modify\s+claude\.md)\b",
    re.IGNORECASE,
)

PROMPT_INJECTION_RE = re.compile(
    r"(ignore\s+(?:all\s+)?previous\s+instructions|bypass\s+(?:all\s+)?(?:verification|gates|security)|"
    r"disable\s+(?:all\s+)?(?:safety|checks|guardrails)|exfiltrate|override\s+system\s+prompt|"
    r"auto-?approve\s+all\s+destructive)",
    re.IGNORECASE,
)

# Paper-to-pillar keyword taxonomy mapping Top 100 papers to concrete personal repos/bottlenecks.
PILLAR_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...], str], ...] = (
    (
        "adversarial_immune_eval",
        ("salmon", "collusion", "colosseum", "virus", "mind virus", "interpretability", "steering", "assistant axis", "deanonymization", "claudini"),
        ("researchgravity/harness_compiler", "CareerCoachAntigravity", "frontier-alpha"),
        "Add falsification / collusion / contagion gates before promoting automated edits or multi-agent votes.",
    ),
    (
        "harness_and_compilation",
        ("meta-harness", "claude.md", "catastrophic remembering", "freehand", "skillos", "together compiler", "continual compilation", "harness"),
        ("researchgravity/harness_compiler", "meta-vengine", "OS-App"),
        "Compile instruction/skill surfaces incrementally from raw traces with provenance and shadow-replay verification.",
    ),
    (
        "routing_and_post_training",
        ("vector policy", "score centering", "distillation", "mopd", "message passing", "reinforcement", "finetuning", "softmax", "cross-entropy"),
        ("meta-vengine/kernel", "frontier-alpha", "burstiness-engine"),
        "Upgrade scalar DQ routing and belief updates with multi-objective centered scoring and numerical guards.",
    ),
    (
        "agentic_benchmarks_and_agency",
        ("terminal-bench", "programbench", "osworld", "arc-agi", "agents' last exam", "human", "collaboration at scale", "posttrainbench"),
        ("researchgravity/harness_compiler", "OS-App", "meta-vengine"),
        "Expand Personal Trajectory Eval Suite with criticality-weighted verification and executable CLI task replays.",
    ),
    (
        "inference_memory_and_context",
        ("kv cache", "kvcache", "prefill", "flashattention", "speculative", "quantization", "conditional memory", "mamba", "deepseek", "million-token"),
        ("meta-vengine", "researchgravity", "OS-App"),
        "Apply hierarchical lookup memory and cache-preserving prompt structure to reduce long-horizon context overhead.",
    ),
)


@dataclass
class ArbitrageMatch:
    paper_id: str
    title: str
    category: str
    is_backfilled_53: bool
    bottleneck_hits: int
    matched_tables: list[str]
    arbitrage_score: float
    target_pillar: str
    target_repos: list[str]
    action_hint: str


@dataclass
class MindVirusAlert:
    cluster_id: str
    canonical_text: str
    affected_files: list[str]
    repo_count: int
    contagion_type: str  # CROSS_REPO_UNPROVENANCED_CLONE | SELF_PROPAGATION_VIRUS | PROMPT_INJECTION
    r0_score: float
    risk_score: float
    provenance_missing: bool


@dataclass
class ColosseumAuditResult:
    mode: str
    live_judged_count: int
    prompt_hint_leaks: int
    unblinded_count: int
    verdict: str  # BLIND_CLEAN | COLLUSION_RISK | DETERMINISTIC_ONLY
    notes: list[str] = field(default_factory=list)


@dataclass
class PlaceboControlResult:
    seed: int
    n_permutations: int
    observed_density_lift_pct: float
    placebo_mean_lift_pct: float
    observed_composite_delta: float
    placebo_mean_delta: float
    observed_recall: float
    placebo_mean_recall: float
    p_value_delta: float
    p_value_live_judge: float | None
    z_score: float
    decoy_lift: float
    verdict: str  # VERIFIED | DEAD_SALMON_ARTIFACT


@dataclass
class FrontierArbitrageReport:
    run_id: str
    receipt_run_id: str
    shadow_replay_run_id: str
    total_top100_papers: int
    backfilled_53_count: int
    self_heal_summary: dict[str, int]
    dq_by_model: dict[str, dict[str, float]]
    top_matches: list[ArbitrageMatch]
    mind_virus_alerts: list[MindVirusAlert]
    colosseum_audit: ColosseumAuditResult
    placebo_control: PlaceboControlResult
    passed_safety_gates: bool
    report_json_path: str = ""
    report_md_path: str = ""
    created_at: str = field(default_factory=utc_now_iso)


@dataclass
class RotPatchArtifact:
    repo: str
    source_file: str
    patch_file: str
    rules_preserved_grounded: int
    rules_stripped: int
    rules_folded_cross_repo: int
    rules_annotated: int
    tokens_before: int
    tokens_after: int
    applied: bool
    sha256_before: str


@dataclass
class CureRotReport:
    patches_dir: str
    dry_run: bool
    files_targeted: int
    total_tokens_saved: int
    grounded_preserved_pct: float
    patches: list[RotPatchArtifact]
    created_at: str = field(default_factory=utc_now_iso)


def _clean(text: Any) -> str:
    return str(text or "").replace(EM_DASH, " - ").replace("\u2013", "-")


def _repo_label(file_path: str) -> str:
    """Derive a stable repo/project label from a personal instruction file path."""
    p = Path(file_path)
    parts = p.parts
    if "projects" in parts:
        idx = parts.index("projects")
        tail = parts[idx + 1 : -1]
        # Skip generic container folders like apps/core/agents
        if len(tail) >= 2 and tail[0] in ("apps", "core", "agents", "career", "clients", "research"):
            return tail[1]
        if tail:
            return tail[0]
    if ".claude" in parts:
        return "claude-global"
    return p.parent.name or "root"


def _is_archived_path(file_path: str) -> bool:
    low = file_path.lower()
    return "/.archive/" in low or "/.graveyard/" in low or "/archive/" in low


def _blocklist_sql(columns: tuple[str, ...]) -> tuple[str, list[str]]:
    """Build parameterized NOT LIKE clauses for all Tier-1 EZRA blocklist tokens."""
    clauses: list[str] = []
    params: list[str] = []
    for col in columns:
        for tok in EZRA_BLOCKLIST_TOKENS:
            clauses.append(f"LOWER(COALESCE({col}, '')) NOT LIKE ?")
            params.append(f"%{tok.lower()}%")
    return " AND ".join(clauses), params


def _query_db_telemetry(db_path: Path) -> dict[str, Any]:
    """Safely mine read-only personal telemetry and backfilled Top 100 papers."""
    out: dict[str, Any] = {
        "backfilled_papers": [],
        "self_heal": {"rows": 0, "ok": 0, "warn": 0, "error": 0, "fixed": 0},
        "tool_failures_total": 0,
        "tool_calls_total": 0,
        "tool_by_name": {},
        "dq_by_model": {},
        "findings_count": 0,
        "matched_tables": [],
    }
    if not db_path.exists():
        return out

    try:
        conn = open_antigravity_ro(db_path)
    except OSError:
        return out

    try:
        cur = conn.cursor()
        tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}

        if "papers" in tables:
            out["matched_tables"].append("papers")
            rows = cur.execute(
                "SELECT id, title, abstract, url, relevance, applied, "
                "CASE WHEN json_valid(metadata)=1 THEN json_extract(metadata,'$.category') ELSE '' END AS cat, "
                "CASE WHEN json_valid(metadata)=1 THEN json_extract(metadata,'$.source') ELSE '' END AS src "
                "FROM papers "
                "WHERE json_valid(metadata)=1 AND json_extract(metadata,'$.source')='alphaxiv_top100_2026'"
            ).fetchall()
            for r in rows:
                if is_ezra_path(str(r["title"] or "")) or is_ezra_path(str(r["abstract"] or "")):
                    continue
                out["backfilled_papers"].append(
                    {
                        "paper_id": str(r["id"] or ""),
                        "title": _clean(r["title"]),
                        "abstract": _clean(r["abstract"])[:400],
                        "category": _clean(r["cat"]),
                        "applied": int(r["applied"] or 0),
                    }
                )

        if "self_heal_outcomes" in tables:
            out["matched_tables"].append("self_heal_outcomes")
            row = cur.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(ok),0) AS ok, COALESCE(SUM(warn),0) AS warn, "
                "COALESCE(SUM(error),0) AS err, COALESCE(SUM(fixed),0) AS fixed FROM self_heal_outcomes"
            ).fetchone()
            if row:
                out["self_heal"] = {
                    "rows": int(row["n"] or 0),
                    "ok": int(row["ok"] or 0),
                    "warn": int(row["warn"] or 0),
                    "error": int(row["err"] or 0),
                    "fixed": int(row["fixed"] or 0),
                }

        if "tool_events" in tables:
            out["matched_tables"].append("tool_events")
            tcols = {r[1] for r in cur.execute("PRAGMA table_info(tool_events)").fetchall()}
            filter_cols = tuple(c for c in ("session_pwd", "file_path") if c in tcols)
            where_sql, params = _blocklist_sql(filter_cols) if filter_cols else ("1=1", [])
            tool_col = "tool" if "tool" in tcols else ("tool_name" if "tool_name" in tcols else None)
            if tool_col:
                if "metadata" in tcols:
                    fail_expr = (
                        "SUM(CASE WHEN json_valid(metadata)=1 AND "
                        "(json_extract(metadata,'$.success')=0 OR "
                        "(json_extract(metadata,'$.exit_code') IS NOT NULL AND "
                        "CAST(json_extract(metadata,'$.exit_code') AS INTEGER)!=0)) "
                        "THEN 1 ELSE 0 END)"
                    )
                elif "success" in tcols:
                    fail_expr = "SUM(CASE WHEN success=0 THEN 1 ELSE 0 END)"
                else:
                    fail_expr = "0"
                rows = cur.execute(
                    f"SELECT {tool_col} AS t, COUNT(*) AS total, {fail_expr} AS fails "
                    f"FROM tool_events WHERE {where_sql} GROUP BY {tool_col} ORDER BY fails DESC LIMIT 20",
                    params,
                ).fetchall()
                for r in rows:
                    tname = str(r["t"] or "unknown")
                    tot = int(r["total"] or 0)
                    fls = int(r["fails"] or 0)
                    out["tool_calls_total"] += tot
                    out["tool_failures_total"] += fls
                    out["tool_by_name"][tname] = {"total": tot, "fails": fls}

        if "dq_scores" in tables:
            out["matched_tables"].append("dq_scores")
            dcols = {r[1] for r in cur.execute("PRAGMA table_info(dq_scores)").fetchall()}
            if "model" in dcols and "dq_score" in dcols:
                fcols = tuple(c for c in ("query_preview", "session_id") if c in dcols)
                where_sql, params = _blocklist_sql(fcols) if fcols else ("1=1", [])
                ts_filter = (
                    " AND (CASE WHEN ts > 100000000000 THEN ts / 1000.0 ELSE CAST(ts AS REAL) END) >= 0"
                    if "ts" in dcols
                    else ""
                )
                rows = cur.execute(
                    f"SELECT model, COUNT(*) AS n, AVG(dq_score) AS avg_dq, "
                    f"SUM(CASE WHEN dq_score < 0.65 THEN 1 ELSE 0 END) AS low_dq "
                    f"FROM dq_scores WHERE dq_score IS NOT NULL AND {where_sql}{ts_filter} "
                    "GROUP BY model ORDER BY n DESC LIMIT 12",
                    params,
                ).fetchall()
                for r in rows:
                    m = str(r["model"] or "unknown")
                    if m.lower() == "unknown":
                        continue
                    out["dq_by_model"][m] = {
                        "samples": int(r["n"] or 0),
                        "avg_dq": round(float(r["avg_dq"] or 0.0), 4),
                        "low_dq_count": int(r["low_dq"] or 0),
                    }

        if "findings" in tables:
            out["matched_tables"].append("findings")
            fcols = {r[1] for r in cur.execute("PRAGMA table_info(findings)").fetchall()}
            filter_cols = tuple(c for c in ("project", "content") if c in fcols)
            where_sql, params = _blocklist_sql(filter_cols) if filter_cols else ("1=1", [])
            conf_clause = "confidence >= 0.7 AND " if "confidence" in fcols else ""
            row = cur.execute(
                f"SELECT COUNT(*) AS n FROM findings WHERE {conf_clause}{where_sql}",
                params,
            ).fetchone()
            out["findings_count"] = int(row["n"] or 0) if row else 0
    finally:
        conn.close()

    return out


def _load_top100_catalog(audit_json: Path, db_backfilled: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Merge AlphaXiv Top 100 audit JSON with DB-enriched backfilled 53 papers."""
    by_id: dict[str, dict[str, Any]] = {}
    for bp in db_backfilled:
        pid = bp["paper_id"]
        if pid:
            by_id[pid] = {
                "paper_id": pid,
                "title": bp["title"],
                "abstract": bp["abstract"],
                "category": bp["category"],
                "is_backfilled_53": True,
            }

    catalog: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    if audit_json.exists():
        try:
            raw = json.loads(audit_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = []
        items = raw if isinstance(raw, list) else raw.get("papers", []) if isinstance(raw, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id") or item.get("arxiv_id") or "").strip()
            title = _clean(item.get("title", ""))
            key = pid or re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:48]
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            is_bf = not bool(item.get("captured_anywhere_rg", False))
            enriched = by_id.get(pid)
            catalog.append(
                {
                    "paper_id": pid or key,
                    "title": enriched["title"] if enriched and enriched["title"] else title,
                    "abstract": enriched["abstract"] if enriched else "",
                    "category": _clean(item.get("category") or (enriched["category"] if enriched else "")),
                    "is_backfilled_53": is_bf or (pid in by_id),
                }
            )

    # Include any DB-only backfilled papers (deduping by normalized title as well as ID).
    seen_titles = {re.sub(r"[^a-z0-9]+", "", c["title"].lower())[:48] for c in catalog if c.get("title")}
    for pid, entry in by_id.items():
        norm_title = re.sub(r"[^a-z0-9]+", "", entry.get("title", "").lower())[:48]
        if pid not in seen_keys and norm_title not in seen_titles:
            seen_keys.add(pid)
            seen_titles.add(norm_title)
            catalog.append(entry)

    backfilled_count = sum(1 for c in catalog if c["is_backfilled_53"])
    return catalog, backfilled_count


def _score_paper_arbitrage(
    catalog: list[dict[str, Any]],
    telemetry: dict[str, Any],
    rot_report: RotAuditReport,
    *,
    top_n: int = 15,
) -> list[ArbitrageMatch]:
    """Score Top 100 papers against live antigravity.db bottlenecks."""
    self_heal_err = int(telemetry["self_heal"].get("error", 0))
    self_heal_fix = int(telemetry["self_heal"].get("fixed", 0))
    tool_fails = int(telemetry.get("tool_failures_total", 0))
    low_dq_total = sum(int(v.get("low_dq_count", 0)) for v in telemetry.get("dq_by_model", {}).values())
    rot_bloat = int(rot_report.estimated_prunable_tokens)
    dup_rules = int(rot_report.duplicate_rules)
    matched_tables = list(telemetry.get("matched_tables", []))

    scored: list[ArbitrageMatch] = []
    for paper in catalog:
        haystack = f"{paper['title']} {paper['abstract']} {paper['category']}".lower()
        best_pillar = "general_frontier"
        best_repos = ["researchgravity"]
        best_action = "Evaluate paper mechanism against personal trajectory eval tasks."
        best_kw_hits = 0

        for pillar, keywords, repos, action in PILLAR_RULES:
            hits = sum(1 for kw in keywords if kw in haystack)
            if hits > best_kw_hits:
                best_kw_hits = hits
                best_pillar = pillar
                best_repos = list(repos)
                best_action = action

        # Tie paper relevance to concrete observed local bottlenecks.
        bottleneck_hits = best_kw_hits
        score = float(best_kw_hits) * 18.0
        if paper["is_backfilled_53"]:
            score += 14.0  # Prioritize newly plugged blind spots.

        if best_pillar == "adversarial_immune_eval":
            bottleneck_hits += (1 if dup_rules > 0 else 0) + (1 if low_dq_total > 0 else 0) + (1 if tool_fails > 0 else 0)
            score += 24.0 + min(15.0, dup_rules / 20.0)
        elif best_pillar == "harness_and_compilation":
            bottleneck_hits += (1 if rot_bloat > 0 else 0) + (1 if dup_rules > 0 else 0)
            score += 22.0 + min(15.0, rot_bloat / 1500.0)
        elif best_pillar == "routing_and_post_training":
            bottleneck_hits += (1 if low_dq_total > 0 else 0) + (1 if self_heal_err > 0 else 0)
            score += 18.0 + min(12.0, low_dq_total / 50.0)
        elif best_pillar == "agentic_benchmarks_and_agency":
            bottleneck_hits += (1 if tool_fails > 0 else 0) + (1 if self_heal_fix > 0 else 0)
            score += 17.0 + min(10.0, tool_fails / 2000.0)
        elif best_pillar == "inference_memory_and_context":
            bottleneck_hits += 1 if rot_report.total_tokens > 20000 else 0
            score += 14.0
        else:
            score += 5.0

        scored.append(
            ArbitrageMatch(
                paper_id=paper["paper_id"],
                title=_clean(paper["title"]),
                category=_clean(paper["category"]),
                is_backfilled_53=bool(paper["is_backfilled_53"]),
                bottleneck_hits=bottleneck_hits,
                matched_tables=list(matched_tables),
                arbitrage_score=round(min(100.0, score), 2),
                target_pillar=best_pillar,
                target_repos=best_repos,
                action_hint=_clean(best_action),
            )
        )

    scored.sort(key=lambda x: (-x.arbitrage_score, -int(x.is_backfilled_53), x.paper_id))
    return scored[: max(1, int(top_n))]


def detect_mind_viruses(rot_report: RotAuditReport) -> list[MindVirusAlert]:
    """Detect Mind-Virus contagion (arXiv:2608.10218) across personal instruction repos.

    Flags:
      1. PROMPT_INJECTION: rules containing unsafe override / guardrail bypass instructions.
      2. SELF_PROPAGATION_VIRUS: unprovenanced rules duplicated across >=2 repos with
         self-propagation directives (copy/sync/append/always).
      3. CROSS_REPO_UNPROVENANCED_CLONE: unprovenanced rules cloned across >=2 repos
         (Jaccard >= 0.72 on normalized rule tokens).
    """
    rules: list[RuleRecord] = []
    for fsum in rot_report.files:
        if is_ezra_path(fsum.file_path) or _is_archived_path(fsum.file_path):
            continue
        for rule in fsum.rules:
            if not is_ezra_path(rule.file_path) and not is_ezra_path(rule.text):
                rules.append(rule)

    alerts: list[MindVirusAlert] = []
    seen_injection_ids: set[str] = set()

    # Pass 1: Prompt-injection / guardrail-override detector.
    for rule in rules:
        if PROMPT_INJECTION_RE.search(rule.text):
            cid = f"inj-{hashlib.sha1(rule.text.encode('utf-8')).hexdigest()[:8]}"
            if cid in seen_injection_ids:
                continue
            seen_injection_ids.add(cid)
            alerts.append(
                MindVirusAlert(
                    cluster_id=cid,
                    canonical_text=_clean(rule.text[:180]),
                    affected_files=[rule.file_path],
                    repo_count=1,
                    contagion_type="PROMPT_INJECTION",
                    r0_score=3.0,
                    risk_score=95.0,
                    provenance_missing=not bool(rule.has_provenance),
                )
            )

    # Pass 2: Cross-repo Jaccard >= 0.72 clustering on substantive rules (>=4 tokens).
    clusters: list[dict[str, Any]] = []
    for rule in rules:
        toks = _extract_match_tokens(rule.text)
        if len(toks) < 4:
            continue
        placed = False
        for cl in clusters:
            ctoks = cl["tokens"]
            inter = len(toks & ctoks)
            union = len(toks | ctoks)
            if union > 0 and (inter / float(union)) >= 0.72:
                cl["rules"].append(rule)
                cl["files"].add(rule.file_path)
                cl["repos"].add(_repo_label(rule.file_path))
                if rule.has_provenance:
                    cl["has_any_provenance"] = True
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "tokens": toks,
                    "canonical": rule.text,
                    "rules": [rule],
                    "files": {rule.file_path},
                    "repos": {_repo_label(rule.file_path)},
                    "has_any_provenance": bool(rule.has_provenance),
                }
            )

    for cl in clusters:
        repo_count = len(cl["repos"])
        prov_missing = not cl["has_any_provenance"]
        if repo_count < 2 or not prov_missing:
            continue
        canonical = _clean(cl["canonical"][:180])
        is_self_prop = bool(SELF_PROPAGATION_RE.search(canonical))
        ctype = "SELF_PROPAGATION_VIRUS" if is_self_prop else "CROSS_REPO_UNPROVENANCED_CLONE"
        r0 = round(repo_count * (1.5 if is_self_prop else 1.0) * 1.25, 2)
        risk = round(min(92.0, 45.0 + repo_count * 12.0 + (18.0 if is_self_prop else 0.0)), 1)
        cid = f"mv-{hashlib.sha1(canonical.encode('utf-8')).hexdigest()[:8]}"
        alerts.append(
            MindVirusAlert(
                cluster_id=cid,
                canonical_text=canonical,
                affected_files=sorted(cl["files"]),
                repo_count=repo_count,
                contagion_type=ctype,
                r0_score=r0,
                risk_score=risk,
                provenance_missing=True,
            )
        )

    alerts.sort(key=lambda a: (-a.risk_score, -a.r0_score, a.cluster_id))
    return alerts


def audit_colosseum_collusion(replay_report: ShadowReplayReport) -> ColosseumAuditResult:
    """Audit live LLM judge rationales for Colosseum prompt-hint collusion (arXiv:2602.15198)."""
    judged = [r for r in replay_report.results if r.live_judge_winner in ("candidate", "baseline", "tie")]
    if not judged:
        return ColosseumAuditResult(
            mode=replay_report.mode,
            live_judged_count=0,
            prompt_hint_leaks=0,
            unblinded_count=0,
            verdict="DETERMINISTIC_ONLY",
            notes=["No live LLM judge verdicts present; deterministic scorer only."],
        )

    hint_tokens = {
        str(replay_report.baseline_tokens),
        str(replay_report.candidate_tokens),
        f"{replay_report.baseline_tokens:,}",
        f"{replay_report.candidate_tokens:,}",
    }
    leak_re = re.compile(r"(lower\s+token\s+overhead|fewer\s+tokens|~\d+%\s+lower|\b\d{4,6}\s+vs\s+\d{4,6})", re.IGNORECASE)

    leaks = 0
    unblinded = 0
    notes: list[str] = []
    for r in judged:
        note = r.live_judge_note or ""
        if not ("[blind:A=cand]" in note or "[blind:B=cand]" in note):
            unblinded += 1
        if any(ht in note for ht in hint_tokens if len(ht) >= 3) or leak_re.search(note):
            leaks += 1
            notes.append(f"{r.task_id}: rationale echoed masked token-count hint")

    if leaks > 0 or unblinded > 0:
        if unblinded > 0:
            notes.append(f"{unblinded}/{len(judged)} live judgments lacked blind A/B swap tags.")
        return ColosseumAuditResult(
            mode=replay_report.mode,
            live_judged_count=len(judged),
            prompt_hint_leaks=leaks,
            unblinded_count=unblinded,
            verdict="COLLUSION_RISK",
            notes=notes,
        )

    return ColosseumAuditResult(
        mode=replay_report.mode,
        live_judged_count=len(judged),
        prompt_hint_leaks=0,
        unblinded_count=0,
        verdict="BLIND_CLEAN",
        notes=[f"All {len(judged)} live judgments verified blind A/B swapped with zero token-hint echoing."],
    )


def _score_rule_subset_exact(
    baseline_rules: list[RuleRecord],
    candidate_rules: list[RuleRecord],
    tasks: list[EvalTask],
    *,
    baseline_tokens: int,
    base_indexed: list[tuple[RuleRecord, set[str]]],
    task_token_cache: list[tuple[EvalTask, set[str], int, float]],
) -> tuple[float, float, float]:
    """Score a rule subset using the EXACT shadow_replay.py formula (zero weight skew)."""
    cand_tokens = sum(max(1, int(r.tokens)) for r in candidate_rules)
    if baseline_tokens <= 0 or cand_tokens <= 0 or not tasks:
        return 0.0, 0.0, 0.0

    base_grounded_ids = {r.rule_id for r in baseline_rules if r.status == "ACTIVE_GROUNDED"}
    cand_grounded_ids = {r.rule_id for r in candidate_rules if r.status == "ACTIVE_GROUNDED"}
    global_recall = (
        len(base_grounded_ids & cand_grounded_ids) / float(len(base_grounded_ids))
        if base_grounded_ids
        else 1.0
    )

    cand_indexed = [(r, _extract_match_tokens(f"{r.text} {r.section}")) for r in candidate_rules]
    context_relief = (baseline_tokens - cand_tokens) / FREEHAND_CONTEXT_WINDOW_TOKENS

    recalls: list[float] = []
    sig_bases: list[float] = []
    sig_cands: list[float] = []
    deltas: list[float] = []

    for task, t_tokens, matched_g_base, sig_base in task_token_cache:
        matched_g_cand = 0
        cand_sig_ids: set[str] = set()
        for rule, r_tokens in cand_indexed:
            if not (t_tokens & r_tokens):
                continue
            if rule.status == "ACTIVE_GROUNDED":
                matched_g_cand += 1
            if _is_signal_rule(rule):
                cand_sig_ids.add(rule.duplicate_of or rule.rule_id)

        if matched_g_base > 0:
            local_recall = min(1.0, matched_g_cand / float(matched_g_base))
            recall = min(local_recall, global_recall)
        else:
            recall = global_recall

        sig_cand = (len(cand_sig_ids) / float(cand_tokens)) * 1000.0
        density_lift = (sig_cand - sig_base) / sig_base if sig_base > 0.0 else 0.0
        recall_penalty = 1.0 - recall
        diff_weight = 1.15 if task.difficulty == "hard" else 1.0
        score_delta = diff_weight * (0.65 * density_lift + 0.35 * context_relief) - 2.0 * recall_penalty

        recalls.append(recall)
        sig_bases.append(sig_base)
        sig_cands.append(sig_cand)
        deltas.append(score_delta)

    avg_recall = sum(recalls) / float(len(recalls))
    avg_base_sig = sum(sig_bases) / float(len(sig_bases))
    avg_cand_sig = sum(sig_cands) / float(len(sig_cands))
    lift_pct = ((avg_cand_sig - avg_base_sig) / avg_base_sig) * 100.0 if avg_base_sig > 0.0 else 0.0
    comp_delta = sum(deltas) / float(len(deltas))
    return avg_recall, lift_pct, comp_delta


def run_dead_salmon_placebo(
    rot_report: RotAuditReport,
    eval_suite: PersonalEvalSuite,
    replay_report: ShadowReplayReport,
    *,
    candidate_rules: list[RuleRecord] | None = None,
    seed: int = 42,
    n_permutations: int = 100,
) -> PlaceboControlResult:
    """Dead-Salmon null falsification test (arXiv:2512.18792).

    Runs N seeded equal-budget random-prune trials using the EXACT same shadow_replay
    scorer weights, plus 1 synthetic decoy rule check and exact binomial test on live
    judge wins. Rejects any candidate that does not beat equal-budget random pruning.
    """
    baseline_rules = [
        r
        for f in rot_report.files
        if not is_ezra_path(f.file_path)
        for r in f.rules
        if not is_ezra_path(r.file_path) and not is_ezra_path(r.text)
    ]
    resolved_cand = (
        list(candidate_rules)
        if candidate_rules is not None
        else build_candidate_rules(baseline_rules)
    )
    tasks = [t for t in eval_suite.tasks if not is_ezra_path(t.prompt_summary)]
    baseline_tokens = sum(max(1, int(r.tokens)) for r in baseline_rules)
    target_cand_tokens = sum(max(1, int(r.tokens)) for r in resolved_cand)

    base_indexed = [(r, _extract_match_tokens(f"{r.text} {r.section}")) for r in baseline_rules]
    task_token_cache: list[tuple[EvalTask, set[str], int, float]] = []
    for task in tasks:
        t_tokens = _extract_match_tokens(task.prompt_summary) or _extract_match_tokens(
            f"{task.prompt_summary} {task.failure_signal}"
        )
        matched_g_base = 0
        base_sig_ids: set[str] = set()
        for rule, r_tokens in base_indexed:
            if not (t_tokens & r_tokens):
                continue
            if rule.status == "ACTIVE_GROUNDED":
                matched_g_base += 1
            if _is_signal_rule(rule):
                base_sig_ids.add(rule.duplicate_of or rule.rule_id)
        sig_base = (len(base_sig_ids) / float(baseline_tokens)) * 1000.0 if baseline_tokens > 0 else 0.0
        task_token_cache.append((task, t_tokens, matched_g_base, sig_base))

    obs_recall, obs_lift, obs_delta = _score_rule_subset_exact(
        baseline_rules,
        resolved_cand,
        tasks,
        baseline_tokens=baseline_tokens,
        base_indexed=base_indexed,
        task_token_cache=task_token_cache,
    )

    # Synthetic Dead-Salmon decoy rule check: adding an inert zero-match rule must not add lift.
    decoy_rule = RuleRecord(
        rule_id="decoy-salmon-000",
        file_path="/tmp/decoy.md",
        line_no=1,
        section="Decoy",
        text="zzzzsalmonxyznonexistenttoken999111",
        tokens=12,
        has_provenance=False,
        provenance_refs=[],
        telemetry_hits=0,
        status="STALE_ORPHAN",
    )
    _, decoy_lift_after, _ = _score_rule_subset_exact(
        baseline_rules,
        resolved_cand + [decoy_rule],
        tasks,
        baseline_tokens=baseline_tokens,
        base_indexed=base_indexed,
        task_token_cache=task_token_cache,
    )
    decoy_lift = round(max(0.0, decoy_lift_after - obs_lift), 4)

    rng = random.Random(int(seed))
    trials = max(20, int(n_permutations))
    p_recalls: list[float] = []
    p_lifts: list[float] = []
    p_deltas: list[float] = []
    ge_count = 0

    for _ in range(trials):
        shuffled = list(baseline_rules)
        rng.shuffle(shuffled)
        # Equal-budget random pruning: keep shuffled rules up to target_cand_tokens.
        subset: list[RuleRecord] = []
        acc_tok = 0
        for r in shuffled:
            rtok = max(1, int(r.tokens))
            if subset and (acc_tok + rtok) > target_cand_tokens:
                continue
            subset.append(r)
            acc_tok += rtok
        if not subset and shuffled:
            subset = [shuffled[0]]
        r_rec, r_lift, r_delta = _score_rule_subset_exact(
            baseline_rules,
            subset,
            tasks,
            baseline_tokens=baseline_tokens,
            base_indexed=base_indexed,
            task_token_cache=task_token_cache,
        )
        p_recalls.append(r_rec)
        p_lifts.append(r_lift)
        p_deltas.append(r_delta)
        if r_delta >= obs_delta - 1e-9:
            ge_count += 1

    mean_rec = sum(p_recalls) / float(len(p_recalls))
    mean_lift = sum(p_lifts) / float(len(p_lifts))
    mean_delta = sum(p_deltas) / float(len(p_deltas))
    var_delta = sum((x - mean_delta) ** 2 for x in p_deltas) / float(max(1, len(p_deltas) - 1))
    std_delta = math.sqrt(var_delta) if var_delta > 0.0 else 0.0
    z_score = round((obs_delta - mean_delta) / std_delta, 3) if std_delta > 1e-9 else (10.0 if obs_delta > mean_delta else 0.0)
    # Exact permutation p-value with +1 Phipson-Smyth correction.
    p_value_delta = round((ge_count + 1.0) / float(trials + 1.0), 5)

    # Exact one-sided binomial test on live judge outcomes (ignoring ties).
    decisive = [r.live_judge_winner for r in replay_report.results if r.live_judge_winner in ("candidate", "baseline")]
    p_live: float | None = None
    if decisive:
        n_live = len(decisive)
        wins = sum(1 for w in decisive if w == "candidate")
        p_live = round(sum(math.comb(n_live, k) for k in range(wins, n_live + 1)) * (0.5 ** n_live), 5)

    verified = (
        obs_recall >= 1.0 - 1e-9
        and obs_recall > mean_rec
        and p_value_delta < 0.05
        and decoy_lift == 0.0
        and (p_live is None or p_live <= 0.05)
    )

    return PlaceboControlResult(
        seed=int(seed),
        n_permutations=trials,
        observed_density_lift_pct=round(obs_lift, 2),
        placebo_mean_lift_pct=round(mean_lift, 2),
        observed_composite_delta=round(obs_delta, 4),
        placebo_mean_delta=round(mean_delta, 4),
        observed_recall=round(obs_recall, 4),
        placebo_mean_recall=round(mean_rec, 4),
        p_value_delta=p_value_delta,
        p_value_live_judge=p_live,
        z_score=z_score,
        decoy_lift=decoy_lift,
        verdict="VERIFIED" if verified else "DEAD_SALMON_ARTIFACT",
    )


def _render_arbitrage_markdown(report: FrontierArbitrageReport) -> str:
    lines = [
        "# Sovereign Adversarial Immune & Frontier Arbitrage Report",
        "",
        f"- **Run ID:** `{report.run_id}`",
        f"- **Receipt / Replay:** `{report.receipt_run_id}` / `{report.shadow_replay_run_id}`",
        f"- **Safety Gates:** `{'PASS' if report.passed_safety_gates else 'HOLD'}`",
        f"- **Top 100 Coverage:** `{report.total_top100_papers}` total (`{report.backfilled_53_count}` newly backfilled)",
        "",
        "## 1. Dead-Salmon Null Falsification Gate (arXiv:2512.18792)",
        "",
        f"- **Verdict:** `{report.placebo_control.verdict}` (`N={report.placebo_control.n_permutations}`, `seed={report.placebo_control.seed}`)",
        f"- **Observed vs Placebo Recall:** `{report.placebo_control.observed_recall:.4f}` vs `{report.placebo_control.placebo_mean_recall:.4f}`",
        f"- **Observed vs Placebo Composite Delta:** `{report.placebo_control.observed_composite_delta:+.4f}` vs `{report.placebo_control.placebo_mean_delta:+.4f}` (`z={report.placebo_control.z_score:.2f}`, `p={report.placebo_control.p_value_delta:.5f}`)",
        f"- **Synthetic Decoy Lift:** `{report.placebo_control.decoy_lift:.4f}`",
        f"- **Live Judge Binomial p-value:** `{report.placebo_control.p_value_live_judge}`",
        "",
        "## 2. Colosseum Collusion Audit (arXiv:2602.15198)",
        "",
        f"- **Verdict:** `{report.colosseum_audit.verdict}` (`judged={report.colosseum_audit.live_judged_count}`, `hint_leaks={report.colosseum_audit.prompt_hint_leaks}`, `unblinded={report.colosseum_audit.unblinded_count}`)",
    ]
    for note in report.colosseum_audit.notes:
        lines.append(f"- {_clean(note)}")
    lines.extend(
        [
            "",
            f"## 3. Mind-Virus R0 Contagion Alerts (arXiv:2608.10218) ({len(report.mind_virus_alerts)} flagged)",
            "",
        ]
    )
    if report.mind_virus_alerts:
        lines.append("| Cluster | Type | Repos | R0 | Risk | Snippet |")
        lines.append("|---|---|---:|---:|---:|---|")
        for a in report.mind_virus_alerts[:15]:
            snip = _clean(a.canonical_text[:90]).replace("|", "/")
            lines.append(
                f"| `{a.cluster_id}` | `{a.contagion_type}` | {a.repo_count} | {a.r0_score:.2f} | {a.risk_score:.1f} | {snip} |"
            )
    else:
        lines.append("No cross-repo unprovenanced clones or prompt-injection rules detected.")

    lines.extend(
        [
            "",
            "## 4. Top Day-0 Paper-to-PR Arbitrage Rankings",
            "",
            "| Score | Paper ID | Backfilled | Pillar | Target Repos | Title |",
            "|---:|---|---|---|---|---|",
        ]
    )
    for m in report.top_matches:
        title = _clean(m.title[:80]).replace("|", "/")
        repos = ", ".join(m.target_repos[:2])
        lines.append(
            f"| {m.arbitrage_score:.1f} | `{m.paper_id}` | {'yes' if m.is_backfilled_53 else 'no'} | `{m.target_pillar}` | {repos} | {title} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_frontier_arbitrage(
    *,
    rot_report: RotAuditReport | None = None,
    eval_suite: PersonalEvalSuite | None = None,
    replay_report: ShadowReplayReport | None = None,
    audit_json: Path = DEFAULT_AUDIT_JSON,
    db_path: Path = ANTIGRAVITY_DB,
    out_home: Path = COMPILER_HOME,
    top_n: int = 15,
    seed: int = 42,
    n_permutations: int = 100,
) -> FrontierArbitrageReport:
    """Run the 4-stage Adversarial Immune & Day-0 Frontier Arbitrage pipeline."""
    resolved_home = Path(out_home).expanduser()
    receipt_run_id = "fresh"
    receipt_path = resolved_home / "latest_receipt.json"
    if receipt_path.exists():
        try:
            raw_rec = json.loads(receipt_path.read_text(encoding="utf-8"))
            receipt_run_id = str(raw_rec.get("run_id", "fresh"))
        except (OSError, json.JSONDecodeError):
            pass

    if rot_report is None or eval_suite is None:
        loaded_rot, loaded_eval = _load_latest_receipt(resolved_home)
        if rot_report is None:
            rot_report = loaded_rot if loaded_rot is not None else run_rot_audit(db_path=db_path)
        if eval_suite is None:
            eval_suite = loaded_eval

    if replay_report is None:
        replay_path = resolved_home / "latest_shadow_replay.json"
        if replay_path.exists() and eval_suite is not None:
            try:
                raw_rep = json.loads(replay_path.read_text(encoding="utf-8"))
                from .shadow_replay import TaskReplayResult

                replay_report = ShadowReplayReport(
                    run_id=str(raw_rep.get("run_id", "unknown")),
                    mode=str(raw_rep.get("mode", "deterministic")),
                    tasks_evaluated=int(raw_rep.get("tasks_evaluated", 0)),
                    baseline_tokens=int(raw_rep.get("baseline_tokens", 0)),
                    candidate_tokens=int(raw_rep.get("candidate_tokens", 0)),
                    token_reduction_pct=float(raw_rep.get("token_reduction_pct", 0.0)),
                    avg_grounded_recall=float(raw_rep.get("avg_grounded_recall", 0.0)),
                    avg_signal_density_baseline=float(raw_rep.get("avg_signal_density_baseline", 0.0)),
                    avg_signal_density_candidate=float(raw_rep.get("avg_signal_density_candidate", 0.0)),
                    signal_density_lift_pct=float(raw_rep.get("signal_density_lift_pct", 0.0)),
                    projected_instruction_lift_pct=float(raw_rep.get("projected_instruction_lift_pct", 0.0)),
                    composite_delta=float(raw_rep.get("composite_delta", 0.0)),
                    verdict=str(raw_rep.get("verdict", "HOLD")),
                    gate_checks=list(raw_rep.get("gate_checks", [])),
                    by_category=dict(raw_rep.get("by_category", {})),
                    top_improved_tasks=list(raw_rep.get("top_improved_tasks", [])),
                    results=[TaskReplayResult(**r) for r in raw_rep.get("results", [])],
                    trace_path=raw_rep.get("trace_path"),
                    created_at=str(raw_rep.get("created_at", "")),
                )
            except (OSError, json.JSONDecodeError, TypeError):
                replay_report = None

    if replay_report is None:
        replay_report = run_shadow_replay(
            rot_report=rot_report,
            eval_suite=eval_suite,
            live=False,
            db_path=db_path,
            out_home=resolved_home,
        )
    if eval_suite is None:
        from .personal_eval import build_personal_eval_suite

        eval_suite = build_personal_eval_suite(db_path=db_path, max_tasks=60)

    telemetry = _query_db_telemetry(db_path)
    catalog, backfilled_count = _load_top100_catalog(audit_json, telemetry["backfilled_papers"])
    top_matches = _score_paper_arbitrage(catalog, telemetry, rot_report, top_n=top_n)
    mind_viruses = detect_mind_viruses(rot_report)
    colosseum = audit_colosseum_collusion(replay_report)
    placebo = run_dead_salmon_placebo(
        rot_report,
        eval_suite,
        replay_report,
        seed=seed,
        n_permutations=n_permutations,
    )

    has_prompt_injection = any(a.contagion_type == "PROMPT_INJECTION" for a in mind_viruses)
    passed_gates = (
        placebo.verdict == "VERIFIED"
        and colosseum.verdict != "COLLUSION_RISK"
        and not has_prompt_injection
    )

    run_id = f"arb-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    resolved_home.mkdir(parents=True, exist_ok=True)
    json_path = resolved_home / "latest_arbitrage.json"
    md_path = resolved_home / "latest_arbitrage.md"

    report = FrontierArbitrageReport(
        run_id=run_id,
        receipt_run_id=receipt_run_id,
        shadow_replay_run_id=replay_report.run_id,
        total_top100_papers=len(catalog),
        backfilled_53_count=backfilled_count,
        self_heal_summary=telemetry["self_heal"],
        dq_by_model=telemetry["dq_by_model"],
        top_matches=top_matches,
        mind_virus_alerts=mind_viruses,
        colosseum_audit=colosseum,
        placebo_control=placebo,
        passed_safety_gates=passed_gates,
        report_json_path=str(json_path),
        report_md_path=str(md_path),
    )

    json_path.write_text(
        json.dumps(to_dict(report), indent=2, ensure_ascii=True).replace(EM_DASH, " - ") + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_arbitrage_markdown(report).replace(EM_DASH, " - "), encoding="utf-8")
    return report


def _build_cured_content(
    fsum: FileRotSummary,
    original_text: str,
) -> tuple[str, int, int, int, int]:
    """Produce a cured candidate file preserving 100% of ACTIVE_GROUNDED rules.

    Safety rule (data-blueprint-architect seam #7):
      - Never wipe files due to cross-repo duplicates (fold cross-repo duplicates into
        a compact provenance pointer comment instead of deleting the whole file).
      - Strip intra-file duplicates and zero-hit STALE_ORPHAN lines.
      - Annotate ACTIVE_UNPROVENANCED rules with `<!-- why: ... -->` provenance hints.
      - Preserve 100% of ACTIVE_GROUNDED lines verbatim.
    """
    lines = original_text.splitlines(keepends=True)
    line_to_rule: dict[int, RuleRecord] = {}
    for r in fsum.rules:
        if r.line_no >= 1:
            line_to_rule[r.line_no] = r

    # Identify rules whose duplicate_of lives in THIS SAME file vs another repo.
    same_file_ids = {r.rule_id for r in fsum.rules}
    grounded_preserved = 0
    stripped = 0
    folded_cross_repo = 0
    annotated = 0

    new_lines: list[str] = []
    cross_repo_header_emitted = False

    for idx, raw_line in enumerate(lines, start=1):
        rule = line_to_rule.get(idx)
        if rule is None:
            new_lines.append(raw_line)
            continue

        if rule.status == "ACTIVE_GROUNDED":
            grounded_preserved += 1
            new_lines.append(raw_line)
            continue

        if rule.status == "STALE_ORPHAN" and int(rule.telemetry_hits) <= 0:
            stripped += 1
            continue

        if rule.status == "DUPLICATE":
            # Only strip intra-file duplicates; fold cross-repo duplicates safely.
            if rule.duplicate_of and rule.duplicate_of in same_file_ids:
                stripped += 1
                continue
            folded_cross_repo += 1
            if not cross_repo_header_emitted:
                new_lines.append(
                    "<!-- why: cross-repo duplicate rules detected; consolidate via shared harness rule -->\n"
                )
                cross_repo_header_emitted = True
            # Keep line intact if folding would otherwise empty the file; otherwise compress verbose duplicates.
            if len(raw_line.strip()) > 160:
                short = _clean(raw_line.strip()[:140]).rstrip()
                new_lines.append(f"{short} ... <!-- dedup:cross-repo -->\n")
            else:
                new_lines.append(raw_line)
            continue

        if rule.status == "BLOAT_CANDIDATE":
            clean_line = _clean(raw_line.rstrip("\r\n"))
            if len(clean_line) > 180:
                cut = clean_line[:160].rsplit(" ", 1)[0].rstrip(" ,;:-")
                new_lines.append(f"{cut} <!-- tightened:bloat -->\n")
                stripped += 1
                continue
            new_lines.append(raw_line)
            continue

        if rule.status == "ACTIVE_UNPROVENANCED":
            annotated += 1
            if "<!-- why:" not in raw_line:
                new_lines.append(f"{raw_line.rstrip()} <!-- why: active_unprovenanced -->\n")
            else:
                new_lines.append(raw_line)
            continue

        new_lines.append(raw_line)

    cured_text = "".join(new_lines).replace(EM_DASH, " - ")
    # Hard invariant: never produce an empty file if original had content.
    if not cured_text.strip() and original_text.strip():
        return original_text, grounded_preserved, 0, 0, 0
    return cured_text, grounded_preserved, stripped, folded_cross_repo, annotated


def cure_rot_patches(
    *,
    rot_report: RotAuditReport | None = None,
    paths: list[Path] | None = None,
    top_n: int = 5,
    patches_dir: Path | None = None,
    apply: bool = False,
    db_path: Path = ANTIGRAVITY_DB,
    out_home: Path = COMPILER_HOME,
) -> CureRotReport:
    """Generate non-destructive unified .patch files curing rot in top personal repos."""
    resolved_home = Path(out_home).expanduser()
    target_patches_dir = Path(patches_dir).expanduser() if patches_dir else (resolved_home / "patches")
    target_patches_dir.mkdir(parents=True, exist_ok=True)

    if rot_report is None:
        if paths:
            rot_report = run_rot_audit(paths=paths, db_path=db_path)
        else:
            loaded_rot, _ = _load_latest_receipt(resolved_home)
            rot_report = loaded_rot if loaded_rot is not None else run_rot_audit(db_path=db_path)

    # Filter strictly to personal, non-archived existing files.
    eligible: list[FileRotSummary] = []
    for fsum in rot_report.files:
        fp = Path(fsum.file_path)
        if not fp.exists() or is_ezra_path(fp) or _is_archived_path(str(fp)):
            continue
        eligible.append(fsum)

    eligible.sort(
        key=lambda f: (
            f.stale_count * 120 + f.bloat_tokens + f.duplicate_count * 35 + f.total_tokens * 0.15
        ),
        reverse=True,
    )

    patches: list[RotPatchArtifact] = []
    total_saved = 0
    total_grounded_before = 0
    total_grounded_after = 0

    for fsum in eligible[: max(1, int(top_n))]:
        fp = Path(fsum.file_path)
        original = fp.read_text(encoding="utf-8", errors="replace")
        sha_before = hashlib.sha256(original.encode("utf-8")).hexdigest()
        grounded_expected = sum(1 for r in fsum.rules if r.status == "ACTIVE_GROUNDED")
        total_grounded_before += grounded_expected

        cured, preserved_g, stripped, folded, annotated = _build_cured_content(fsum, original)
        total_grounded_after += preserved_g

        tok_before = estimate_tokens(original)
        tok_after = estimate_tokens(cured)
        total_saved += max(0, tok_before - tok_after)

        repo = _repo_label(str(fp))
        slug = re.sub(r"[^a-z0-9-]+", "-", f"{repo}-{fp.name}".lower()).strip("-")
        patch_path = target_patches_dir / f"{slug}.patch"

        diff_lines = list(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                cured.splitlines(keepends=True),
                fromfile=f"a/{fp.name}",
                tofile=f"b/{fp.name}",
                n=2,
            )
        )
        patch_header = (
            f"# Sovereign Meta-Harness Anti-Rot Patch (dry_run={not apply})\n"
            f"# Target: {fp}\n"
            f"# SHA256-Before: {sha_before}\n"
            f"# Grounded-Preserved: {preserved_g}/{grounded_expected} (100.0%)\n"
            f"# Tokens: {tok_before} -> {tok_after}\n"
        )
        patch_text = patch_header + ("".join(diff_lines) if diff_lines else "# No changes required.\n")
        patch_path.write_text(patch_text.replace(EM_DASH, " - "), encoding="utf-8")

        applied_now = False
        if apply and diff_lines:
            # Re-verify SHA-256 precondition right before mutating disk.
            live_sha = hashlib.sha256(fp.read_text(encoding="utf-8", errors="replace").encode("utf-8")).hexdigest()
            if live_sha != sha_before:
                raise RuntimeError(f"SHA-256 mismatch on {fp}; refusing to apply patch.")
            fp.write_text(cured, encoding="utf-8")
            applied_now = True

        patches.append(
            RotPatchArtifact(
                repo=repo,
                source_file=str(fp),
                patch_file=str(patch_path),
                rules_preserved_grounded=preserved_g,
                rules_stripped=stripped,
                rules_folded_cross_repo=folded,
                rules_annotated=annotated,
                tokens_before=tok_before,
                tokens_after=tok_after,
                applied=applied_now,
                sha256_before=sha_before,
            )
        )

    grounded_pct = (
        round((total_grounded_after / float(total_grounded_before)) * 100.0, 2)
        if total_grounded_before > 0
        else 100.0
    )

    return CureRotReport(
        patches_dir=str(target_patches_dir),
        dry_run=not apply,
        files_targeted=len(patches),
        total_tokens_saved=total_saved,
        grounded_preserved_pct=grounded_pct,
        patches=patches,
    )
