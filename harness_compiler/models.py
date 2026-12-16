"""Shared data contracts and Tier-1 isolation helpers for harness_compiler."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EZRA_BLOCKLIST_TOKENS: tuple[str, ...] = (
    "ezra",
    "helloezra",
    "adecco",
)

VALID_RULE_STATUSES: tuple[str, ...] = (
    "ACTIVE_GROUNDED",
    "ACTIVE_UNPROVENANCED",
    "STALE_ORPHAN",
    "DUPLICATE",
    "BLOAT_CANDIDATE",
)

VALID_SKILL_ACTIONS: tuple[str, ...] = (
    "KEEP",
    "PORTABILIZE",
    "MERGE",
    "PRUNE",
)

VALID_TARGET_PILLARS: tuple[str, ...] = (
    "FREEHAND_RUNTIME",
    "ANTI_ROT_PROVENANCE",
    "SKILLOS_CURATION",
    "META_HARNESS_LOOP",
)


def is_ezra_path(text: str | Path | None) -> bool:
    """Return True if path or text references EZRA or Adecco employer assets."""
    if not text:
        return False
    lowered = str(text).lower()
    return any(token in lowered for token in EZRA_BLOCKLIST_TOKENS)


def estimate_tokens(text: str) -> int:
    """Approximate LLM token count (~4 chars/token, minimum 1 for non-empty text)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class RuleRecord:
    rule_id: str
    file_path: str
    line_no: int
    section: str
    text: str
    tokens: int
    has_provenance: bool
    provenance_refs: list[str]
    telemetry_hits: int
    status: str  # ACTIVE_GROUNDED | ACTIVE_UNPROVENANCED | STALE_ORPHAN | DUPLICATE | BLOAT_CANDIDATE
    duplicate_of: str | None = None
    suggested_comment: str = ""


@dataclass
class FileRotSummary:
    file_path: str
    total_lines: int
    total_tokens: int
    rule_count: int
    provenance_coverage_pct: float
    bloat_tokens: int
    duplicate_count: int
    stale_count: int
    catastrophic_risk_score: float
    rules: list[RuleRecord]


@dataclass
class RotAuditReport:
    scanned_files: int
    total_rules: int
    total_tokens: int
    provenance_coverage_pct: float
    estimated_prunable_tokens: int
    prunable_pct: float
    duplicate_rules: int
    overall_risk_score: float
    files: list[FileRotSummary]
    candidate_diff_path: str | None = None
    generated_at: str = ""


@dataclass
class EvalTask:
    task_id: str
    source: str
    category: str
    prompt_summary: str
    difficulty: str
    historical_model: str
    historical_dq: float | None
    failure_signal: str
    created_at: str


@dataclass
class ModelRoutingStats:
    model: str
    samples: int
    avg_dq: float
    min_dq: float
    max_dq: float


@dataclass
class FreehandMeter:
    shell_tool_calls: int
    memory_items: int
    instruction_tokens: int
    instruction_overhead_ratio: float
    auto_fix_count: int
    self_heal_checks: int
    recommended_cage_reduction_pct: float


@dataclass
class PersonalEvalSuite:
    suite_path: str
    task_count: int
    by_category: dict[str, int]
    model_matrix: list[ModelRoutingStats]
    freehand_meter: FreehandMeter
    tasks: list[EvalTask]
    generated_at: str = ""


@dataclass
class SkillAuditEntry:
    name: str
    path: str
    tokens: int
    has_frontmatter: bool
    portable_score: float
    vendor_lock_signals: list[str]
    usage_hits: int
    action: str  # KEEP | PORTABILIZE | MERGE | PRUNE
    overlap_with: list[str]
    notes: str = ""


@dataclass
class SkillCurationReport:
    total_skills: int
    total_tokens: int
    avg_portability: float
    action_counts: dict[str, int]
    skills: list[SkillAuditEntry]
    generated_at: str = ""


@dataclass
class PaperBridgeProposal:
    paper_id: str
    title: str
    category: str
    relevance: int
    target_pillar: str  # FREEHAND_RUNTIME | ANTI_ROT_PROVENANCE | SKILLOS_CURATION | META_HARNESS_LOOP
    hypothesis: str
    mutation_diff_outline: str
    eval_slice_category: str
    expected_gain: str


@dataclass
class CompileRunReceipt:
    run_id: str
    run_dir: str
    passed_verify_before_commit: bool
    gate_checks: list[dict]
    rot_report: RotAuditReport
    eval_suite: PersonalEvalSuite
    skill_report: SkillCurationReport
    paper_proposals: list[PaperBridgeProposal]
    report_html_path: str | None = None
    report_md_path: str | None = None
    created_at: str = ""


def to_dict(obj: Any) -> Any:
    """Recursively convert dataclasses and containers to plain JSON-ready dicts."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, list):
        return [to_dict(item) for item in obj]
    if isinstance(obj, tuple):
        return [to_dict(item) for item in obj]
    if isinstance(obj, dict):
        return {str(key): to_dict(val) for key, val in obj.items()}
    if isinstance(obj, Path):
        return str(obj)
    return obj
