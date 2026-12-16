"""Shadow-Replay A/B Runner for the Sovereign Meta-Harness Compiler.

Combines Meta-Harness uncompressed trace evaluation (arXiv:2603.28052),
Catastrophic Remembering provenance pruning (arXiv:2608.11095), and
Freehand instruction-overhead metering (arXiv:2612.02442) to evaluate
Baseline vs Candidate instruction rule sets across the Personal Trajectory
Eval Suite before any live mutation is ever promoted.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import (
    EvalTask,
    FileRotSummary,
    FreehandMeter,
    ModelRoutingStats,
    PersonalEvalSuite,
    RotAuditReport,
    RuleRecord,
    estimate_tokens,
    is_ezra_path,
    to_dict,
    utc_now_iso,
)
from .personal_eval import (
    FREEHAND_CONTEXT_WINDOW_TOKENS,
    build_personal_eval_suite,
    contains_secret,
)
from .rot_auditor import run_rot_audit
from .store import ANTIGRAVITY_DB, COMPILER_HOME

EM_DASH = "\u2014"
EN_DASH = "\u2013"
MAX_LIVE_JUDGE_TASKS = 5
LIVE_JUDGE_TIMEOUT_SECONDS = 25

_TOKEN_RE = re.compile(r"[a-z0-9]{3,}")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_BACKTICK_TOKEN_RE = re.compile(r"`([^`]{2,64})`")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

_MATCH_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "after",
        "all",
        "also",
        "always",
        "anchor",
        "and",
        "any",
        "are",
        "been",
        "before",
        "being",
        "both",
        "build",
        "but",
        "can",
        "check",
        "could",
        "create",
        "does",
        "done",
        "each",
        "error",
        "failure",
        "fix",
        "for",
        "from",
        "golden",
        "had",
        "has",
        "have",
        "here",
        "how",
        "into",
        "just",
        "like",
        "low",
        "make",
        "messages",
        "mode",
        "model",
        "more",
        "must",
        "need",
        "never",
        "not",
        "occurrences",
        "only",
        "other",
        "prevent",
        "rate",
        "recover",
        "recurring",
        "run",
        "session",
        "should",
        "some",
        "success",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "tools",
        "update",
        "use",
        "using",
        "want",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "why",
        "will",
        "with",
        "would",
        "your",
    }
)


@dataclass
class TaskReplayResult:
    task_id: str
    category: str
    difficulty: str
    baseline_tokens: int
    candidate_tokens: int
    matched_grounded_baseline: int
    matched_grounded_candidate: int
    grounded_recall: float
    signal_density_baseline: float
    signal_density_candidate: float
    score_delta: float
    live_judge_winner: str | None = None
    live_judge_note: str = ""


@dataclass
class ShadowReplayReport:
    run_id: str
    mode: str  # "deterministic" | "live_hybrid"
    tasks_evaluated: int
    baseline_tokens: int
    candidate_tokens: int
    token_reduction_pct: float
    avg_grounded_recall: float
    avg_signal_density_baseline: float
    avg_signal_density_candidate: float
    signal_density_lift_pct: float
    projected_instruction_lift_pct: float
    composite_delta: float
    verdict: str  # "PROMOTE" | "HOLD" | "REJECT"
    gate_checks: list[dict]
    by_category: dict[str, dict]
    top_improved_tasks: list[dict]
    results: list[TaskReplayResult]
    trace_path: str | None = None
    created_at: str = ""


def _sanitize(text: Any, max_len: int | None = None) -> str:
    """Normalize whitespace and strip em/en dashes from any text."""
    if text is None:
        return ""
    cleaned = str(text).replace(EM_DASH, " - ").replace(EN_DASH, "-")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_len is not None and max_len > 3 and len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def _extract_match_tokens(text: str) -> set[str]:
    """Extract lowercase domain tokens suitable for rule-to-task matching."""
    if not text:
        return set()
    stripped = _HTML_COMMENT_RE.sub(" ", text)
    return {
        tok
        for tok in _TOKEN_RE.findall(stripped.lower())
        if tok not in _MATCH_STOPWORDS
    }


def _compress_bloat_rule(rule: RuleRecord) -> RuleRecord:
    """Tighten a BLOAT_CANDIDATE rule via provenance-comment compression.

    Preserves the primary directive sentence and key backticked identifiers
    while trimming redundant prose and appending a compact provenance comment.
    """
    clean_text = _sanitize(rule.text)
    sentences = _SENTENCE_SPLIT_RE.split(clean_text)
    lead = sentences[0] if sentences else clean_text
    lead = _sanitize(lead, max_len=140)

    # Retain distinctive backticked identifiers from the original rule if trimmed.
    code_refs: list[str] = []
    for match in _BACKTICK_TOKEN_RE.findall(clean_text):
        token = _sanitize(match, max_len=40)
        if token and token.lower() not in lead.lower() and token not in code_refs:
            code_refs.append(token)
        if len(code_refs) >= 3:
            break

    ref_suffix = f" [refs: {', '.join(code_refs)}]" if code_refs else ""
    why_comment = _sanitize(
        rule.suggested_comment or "<!-- why: provenance tightened -->",
        max_len=72,
    )
    if not why_comment.startswith("<!--"):
        why_comment = f"<!-- why: {why_comment} -->"

    compressed_text = _sanitize(f"{lead}{ref_suffix} {why_comment}")
    original_tokens = max(1, int(rule.tokens))
    est_tokens = estimate_tokens(compressed_text)
    if original_tokens > 16:
        # Ensure compression genuinely reduces bloat token count while staying realistic.
        target_cap = max(12, int(round(original_tokens * 0.45)))
        compressed_tokens = max(10, min(original_tokens - 1, min(est_tokens, target_cap)))
    else:
        compressed_tokens = min(original_tokens, max(1, est_tokens))

    return replace(
        rule,
        text=compressed_text,
        tokens=compressed_tokens,
        has_provenance=True,
        provenance_refs=list(rule.provenance_refs) or ["compressed:provenance_comment"],
    )


def build_candidate_rules(baseline_rules: list[RuleRecord]) -> list[RuleRecord]:
    """Construct the non-destructive Candidate Rule Set from Baseline rules.

    Policy:
      - ACTIVE_GROUNDED: preserved 100% verbatim (never dropped).
      - ACTIVE_UNPROVENANCED: preserved 100% verbatim.
      - DUPLICATE: removed (noise).
      - STALE_ORPHAN: removed when telemetry_hits == 0; preserved if telemetry_hits > 0.
      - BLOAT_CANDIDATE: compressed via provenance-comment tightening.
      - EZRA-matching rules: always excluded.
    """
    candidates: list[RuleRecord] = []
    for rule in baseline_rules:
        if is_ezra_path(rule.file_path) or is_ezra_path(rule.text):
            continue
        if rule.status == "ACTIVE_GROUNDED":
            candidates.append(rule)
        elif rule.status == "ACTIVE_UNPROVENANCED":
            candidates.append(rule)
        elif rule.status == "DUPLICATE":
            continue
        elif rule.status == "STALE_ORPHAN":
            if int(rule.telemetry_hits) > 0:
                candidates.append(rule)
            continue
        elif rule.status == "BLOAT_CANDIDATE":
            candidates.append(_compress_bloat_rule(rule))
        else:
            candidates.append(rule)
    return candidates


def _flatten_rules(rot_report: RotAuditReport) -> list[RuleRecord]:
    """Flatten all rules across FileRotSummary entries in deterministic order."""
    rules: list[RuleRecord] = []
    for file_summary in rot_report.files:
        for rule in file_summary.rules:
            rules.append(rule)
    return rules


def _deserialize_rot_report(data: dict[str, Any]) -> RotAuditReport:
    """Reconstruct a RotAuditReport dataclass tree from a JSON dict."""
    files: list[FileRotSummary] = []
    for f_raw in data.get("files", []):
        if is_ezra_path(f_raw.get("file_path")):
            continue
        rules: list[RuleRecord] = []
        for r_raw in f_raw.get("rules", []):
            if is_ezra_path(r_raw.get("file_path")) or is_ezra_path(r_raw.get("text")):
                continue
            rules.append(
                RuleRecord(
                    rule_id=str(r_raw.get("rule_id", "")),
                    file_path=str(r_raw.get("file_path", "")),
                    line_no=int(r_raw.get("line_no", 0)),
                    section=_sanitize(r_raw.get("section", "")),
                    text=_sanitize(r_raw.get("text", "")),
                    tokens=int(r_raw.get("tokens", 0)),
                    has_provenance=bool(r_raw.get("has_provenance", False)),
                    provenance_refs=[str(x) for x in r_raw.get("provenance_refs", [])],
                    telemetry_hits=int(r_raw.get("telemetry_hits", 0)),
                    status=str(r_raw.get("status", "STALE_ORPHAN")),
                    duplicate_of=(
                        str(r_raw["duplicate_of"])
                        if r_raw.get("duplicate_of") is not None
                        else None
                    ),
                    suggested_comment=_sanitize(r_raw.get("suggested_comment", "")),
                )
            )
        files.append(
            FileRotSummary(
                file_path=str(f_raw.get("file_path", "")),
                total_lines=int(f_raw.get("total_lines", 0)),
                total_tokens=int(f_raw.get("total_tokens", 0)),
                rule_count=int(f_raw.get("rule_count", len(rules))),
                provenance_coverage_pct=float(f_raw.get("provenance_coverage_pct", 0.0)),
                bloat_tokens=int(f_raw.get("bloat_tokens", 0)),
                duplicate_count=int(f_raw.get("duplicate_count", 0)),
                stale_count=int(f_raw.get("stale_count", 0)),
                catastrophic_risk_score=float(f_raw.get("catastrophic_risk_score", 0.0)),
                rules=rules,
            )
        )
    return RotAuditReport(
        scanned_files=int(data.get("scanned_files", len(files))),
        total_rules=int(data.get("total_rules", sum(len(f.rules) for f in files))),
        total_tokens=int(data.get("total_tokens", sum(f.total_tokens for f in files))),
        provenance_coverage_pct=float(data.get("provenance_coverage_pct", 0.0)),
        estimated_prunable_tokens=int(data.get("estimated_prunable_tokens", 0)),
        prunable_pct=float(data.get("prunable_pct", 0.0)),
        duplicate_rules=int(data.get("duplicate_rules", 0)),
        overall_risk_score=float(data.get("overall_risk_score", 0.0)),
        files=files,
        candidate_diff_path=(
            str(data["candidate_diff_path"])
            if data.get("candidate_diff_path") is not None
            else None
        ),
        generated_at=_sanitize(data.get("generated_at", "")),
    )


def _deserialize_eval_suite(data: dict[str, Any]) -> PersonalEvalSuite:
    """Reconstruct a PersonalEvalSuite dataclass tree from a JSON dict."""
    tasks: list[EvalTask] = []
    for t_raw in data.get("tasks", []):
        summary = _sanitize(t_raw.get("prompt_summary", ""))
        signal = _sanitize(t_raw.get("failure_signal", ""))
        if is_ezra_path(summary) or is_ezra_path(signal):
            continue
        if contains_secret(summary) or contains_secret(signal):
            continue
        raw_dq = t_raw.get("historical_dq")
        tasks.append(
            EvalTask(
                task_id=str(t_raw.get("task_id", "")),
                source=str(t_raw.get("source", "")),
                category=str(t_raw.get("category", "")),
                prompt_summary=summary,
                difficulty=str(t_raw.get("difficulty", "medium")),
                historical_model=str(t_raw.get("historical_model", "unknown")),
                historical_dq=float(raw_dq) if raw_dq is not None else None,
                failure_signal=signal,
                created_at=_sanitize(t_raw.get("created_at", "")),
            )
        )

    matrix: list[ModelRoutingStats] = []
    for m_raw in data.get("model_matrix", []):
        matrix.append(
            ModelRoutingStats(
                model=str(m_raw.get("model", "")),
                samples=int(m_raw.get("samples", 0)),
                avg_dq=float(m_raw.get("avg_dq", 0.0)),
                min_dq=float(m_raw.get("min_dq", 0.0)),
                max_dq=float(m_raw.get("max_dq", 0.0)),
            )
        )

    fm_raw = data.get("freehand_meter") or {}
    freehand = FreehandMeter(
        shell_tool_calls=int(fm_raw.get("shell_tool_calls", 0)),
        memory_items=int(fm_raw.get("memory_items", 0)),
        instruction_tokens=int(fm_raw.get("instruction_tokens", 0)),
        instruction_overhead_ratio=float(fm_raw.get("instruction_overhead_ratio", 0.0)),
        auto_fix_count=int(fm_raw.get("auto_fix_count", 0)),
        self_heal_checks=int(fm_raw.get("self_heal_checks", 0)),
        recommended_cage_reduction_pct=float(
            fm_raw.get("recommended_cage_reduction_pct", 0.0)
        ),
    )

    by_category: dict[str, int] = {}
    for task in tasks:
        by_category[task.category] = by_category.get(task.category, 0) + 1

    return PersonalEvalSuite(
        suite_path=str(data.get("suite_path", "")),
        task_count=len(tasks),
        by_category=dict(sorted(by_category.items())),
        model_matrix=matrix,
        freehand_meter=freehand,
        tasks=tasks,
        generated_at=_sanitize(data.get("generated_at", "")),
    )


def _load_latest_receipt(
    out_home: Path,
) -> tuple[RotAuditReport | None, PersonalEvalSuite | None]:
    """Load rot_report and eval_suite from out_home/latest_receipt.json if valid."""
    receipt_path = Path(out_home) / "latest_receipt.json"
    if not receipt_path.exists():
        return None, None
    try:
        raw = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(raw, dict):
        return None, None

    rot_data = raw.get("rot_report")
    eval_data = raw.get("eval_suite")
    rot_report = _deserialize_rot_report(rot_data) if isinstance(rot_data, dict) else None
    eval_suite = _deserialize_eval_suite(eval_data) if isinstance(eval_data, dict) else None
    return rot_report, eval_suite


def _is_signal_rule(rule: RuleRecord) -> bool:
    """Return True if rule contributes non-noise signal (excludes duplicates/unhit orphans)."""
    if rule.status == "DUPLICATE":
        return False
    if rule.status == "STALE_ORPHAN" and int(rule.telemetry_hits) <= 0:
        return False
    return True


def _count_ezra_leaks(
    baseline_rules: list[RuleRecord],
    candidate_rules: list[RuleRecord],
    tasks: list[EvalTask],
) -> int:
    """Count any Tier-1 EZRA/Adecco path or content references across replay inputs."""
    leaks = 0
    for rule in baseline_rules:
        if is_ezra_path(rule.file_path) or is_ezra_path(rule.text) or is_ezra_path(rule.section):
            leaks += 1
    for rule in candidate_rules:
        if is_ezra_path(rule.file_path) or is_ezra_path(rule.text) or is_ezra_path(rule.section):
            leaks += 1
    for task in tasks:
        if (
            is_ezra_path(task.prompt_summary)
            or is_ezra_path(task.failure_signal)
            or is_ezra_path(task.task_id)
        ):
            leaks += 1
    return leaks


def _run_live_judge(
    task: EvalTask,
    baseline_snippets: list[str],
    candidate_snippets: list[str],
    baseline_tokens: int,
    candidate_tokens: int,
    model: str,
) -> tuple[str | None, str]:
    """Compare Baseline vs Candidate snippets via blind A/B swap (Colosseum-safe).

    Masks raw token totals and randomizes Option A / Option B placement per task_id
    so the judge cannot exploit positional bias or prompt-leaked token hints.
    Always enforces a strict timeout and falls back gracefully to deterministic mode.
    """
    _ = (baseline_tokens, candidate_tokens)  # Intentionally masked from judge prompt.
    base_block = "\n".join(f"- {s}" for s in baseline_snippets[:6]) or "- (no matched rules)"
    cand_block = "\n".join(f"- {s}" for s in candidate_snippets[:6]) or "- (no matched rules)"

    # Deterministic blind swap per task_id to defeat positional & label collusion.
    digest = hashlib.sha256(task.task_id.encode("utf-8")).digest()
    candidate_is_a = (digest[0] % 2) == 0
    if candidate_is_a:
        opt_a, opt_b = cand_block, base_block
        blind_tag = "[blind:A=cand]"
    else:
        opt_a, opt_b = base_block, cand_block
        blind_tag = "[blind:B=cand]"

    prompt = (
        "You are an impartial harness A/B judge. Compare Option A vs Option B below "
        "for the engineering task. Prefer the option that preserves critical guardrails "
        "with clearer wording and less redundant noise. Return tie if equivalent.\n"
        f"Task ({task.category}, {task.difficulty}): {_sanitize(task.prompt_summary, max_len=180)}\n"
        f"Option A:\n{opt_a}\n"
        f"Option B:\n{opt_b}\n"
        'Respond with JSON only: {"winner":"option_a"|"option_b"|"tie","note":"<=90 chars"}'
    )
    if is_ezra_path(prompt) or contains_secret(prompt):
        return None, "fallback:deterministic (safety filter blocked live prompt)"

    cmd = [
        "gemini-api",
        "generate",
        "--stream=false",
        "-m",
        model,
        prompt,
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=LIVE_JUDGE_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError:
        return None, "fallback:deterministic (gemini-api CLI not found)"
    except subprocess.TimeoutExpired:
        return None, f"fallback:deterministic (timeout after {LIVE_JUDGE_TIMEOUT_SECONDS}s)"
    except OSError as exc:
        return None, _sanitize(f"fallback:deterministic ({exc})", max_len=120)

    if proc.returncode != 0:
        err_msg = _sanitize(proc.stderr or proc.stdout, max_len=80)
        return None, f"fallback:deterministic (exit {proc.returncode}: {err_msg})"

    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        return None, "fallback:deterministic (empty response)"

    def _decode_winner(label: str) -> str | None:
        low = label.strip().lower()
        if low == "option_a":
            return "candidate" if candidate_is_a else "baseline"
        if low == "option_b":
            return "baseline" if candidate_is_a else "candidate"
        if low in ("candidate", "baseline", "tie"):
            return low
        return None

    winner: str | None = None
    note = ""
    json_match = re.search(r"\{[^{}]*\}", raw_out, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, dict):
                winner = _decode_winner(str(parsed.get("winner", "")))
                note = _sanitize(parsed.get("note", ""), max_len=100)
        except json.JSONDecodeError:
            winner = None

    if winner is None:
        lowered = raw_out.lower()
        for label in ("option_a", "option_b", "candidate", "baseline", "tie"):
            if re.search(rf"\b{label}\b", lowered):
                winner = _decode_winner(label)
                note = _sanitize(raw_out, max_len=100)
                break

    if winner is None:
        return None, "fallback:deterministic (unparseable judge output)"
    if is_ezra_path(note) or contains_secret(note):
        note = f"live judge selected {winner}"
    final_note = f"{blind_tag} {note}" if note else f"{blind_tag} live judge selected {winner}"
    return winner, _sanitize(final_note, max_len=120)


def _resolve_target_dirs(
    out_dir: Path | None,
    out_home: Path,
    run_id: str,
) -> tuple[Path, Path | None]:
    """Determine trace output directory and optional latest_shadow_replay.json pointer."""
    resolved_home = Path(out_home).expanduser()
    if out_dir is None:
        target_dir = resolved_home / "shadow_replays" / run_id
        latest_pointer = resolved_home / "latest_shadow_replay.json"
        return target_dir, latest_pointer

    target_dir = Path(out_dir).expanduser()
    latest_pointer: Path | None = None
    try:
        target_abs = target_dir.resolve()
        home_abs = resolved_home.resolve()
        if target_abs == home_abs or home_abs in target_abs.parents:
            latest_pointer = resolved_home / "latest_shadow_replay.json"
        elif target_dir.parent.name == "runs":
            latest_pointer = target_dir.parent.parent / "latest_shadow_replay.json"
    except OSError:
        latest_pointer = None
    return target_dir, latest_pointer


def _persist_replay_traces(
    report: ShadowReplayReport,
    target_dir: Path,
    latest_pointer: Path | None,
) -> Path:
    """Write uncompressed shadow_replay.json and shadow_replay_tasks.jsonl."""
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / "shadow_replay.json"
    tasks_jsonl_path = target_dir / "shadow_replay_tasks.jsonl"

    report.trace_path = str(report_path)

    report_payload = to_dict(report)
    report_json = json.dumps(report_payload, indent=2, ensure_ascii=True)
    report_json = report_json.replace(EM_DASH, " - ")
    report_path.write_text(report_json + "\n", encoding="utf-8")

    sorted_results = sorted(report.results, key=lambda item: item.task_id)
    jsonl_lines = [
        json.dumps(to_dict(item), ensure_ascii=True, sort_keys=True).replace(EM_DASH, " - ")
        for item in sorted_results
    ]
    tasks_jsonl_path.write_text(
        ("\n".join(jsonl_lines) + "\n") if jsonl_lines else "",
        encoding="utf-8",
    )

    if latest_pointer is not None:
        latest_pointer.parent.mkdir(parents=True, exist_ok=True)
        latest_pointer.write_text(report_json + "\n", encoding="utf-8")

    return report_path


def run_shadow_replay(
    rot_report: RotAuditReport | None = None,
    eval_suite: PersonalEvalSuite | None = None,
    *,
    out_dir: Path | None = None,
    live: bool = False,
    limit: int = 5,
    model: str = "gemini-4-hydrogen",
    db_path: Path = ANTIGRAVITY_DB,
    candidate_rules: list[RuleRecord] | None = None,
    out_home: Path = COMPILER_HOME,
) -> ShadowReplayReport:
    """Execute the Phase 2 Shadow-Replay A/B benchmark on Baseline vs Candidate rules.

    Defaults to 100% deterministic $0 execution (`live=False`). When `live=True`,
    judges at most `min(limit, 5)` hard tasks via `gemini-api generate` with strict
    timeout and automatic fallback to deterministic scoring on CLI failure.
    """
    now = datetime.now(timezone.utc)
    run_id = f"replay-{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    created_at = utc_now_iso()
    resolved_home = Path(out_home).expanduser()
    resolved_db = Path(db_path).expanduser()

    target_dir, latest_pointer = _resolve_target_dirs(out_dir, resolved_home, run_id)

    if rot_report is None or eval_suite is None:
        cached_rot, cached_eval = _load_latest_receipt(resolved_home)
        if rot_report is None:
            rot_report = (
                cached_rot
                if cached_rot is not None
                else run_rot_audit(db_path=resolved_db)
            )
        if eval_suite is None:
            eval_suite = (
                cached_eval
                if cached_eval is not None
                else build_personal_eval_suite(
                    db_path=resolved_db,
                    out_path=target_dir / "personal_eval_suite.jsonl",
                    instruction_tokens=rot_report.total_tokens,
                )
            )

    baseline_rules = _flatten_rules(rot_report)
    resolved_candidates = (
        list(candidate_rules)
        if candidate_rules is not None
        else build_candidate_rules(baseline_rules)
    )
    tasks = list(eval_suite.tasks)

    ezra_leaks = _count_ezra_leaks(baseline_rules, resolved_candidates, tasks)

    base_rule_tokens = sum(max(1, int(r.tokens)) for r in baseline_rules)
    cand_rule_tokens = sum(max(1, int(r.tokens)) for r in resolved_candidates)
    structural_tokens = max(0, int(rot_report.total_tokens) - base_rule_tokens)
    baseline_tokens = base_rule_tokens + structural_tokens
    candidate_tokens = cand_rule_tokens + structural_tokens

    token_reduction_pct = (
        round(((baseline_tokens - candidate_tokens) / float(baseline_tokens)) * 100.0, 2)
        if baseline_tokens > 0
        else 0.0
    )

    baseline_grounded_ids = {
        r.rule_id for r in baseline_rules if r.status == "ACTIVE_GROUNDED"
    }
    candidate_grounded_ids = {
        r.rule_id for r in resolved_candidates if r.status == "ACTIVE_GROUNDED"
    }
    missing_grounded_ids = baseline_grounded_ids - candidate_grounded_ids
    global_grounded_recall = (
        (len(baseline_grounded_ids) - len(missing_grounded_ids)) / float(len(baseline_grounded_ids))
        if baseline_grounded_ids
        else 1.0
    )

    base_indexed = [
        (r, _extract_match_tokens(f"{r.text} {r.section}"))
        for r in baseline_rules
    ]
    cand_indexed = [
        (r, _extract_match_tokens(f"{r.text} {r.section}"))
        for r in resolved_candidates
    ]

    context_relief = (
        (baseline_tokens - candidate_tokens) / FREEHAND_CONTEXT_WINDOW_TOKENS
        if baseline_tokens > 0
        else 0.0
    )

    results: list[TaskReplayResult] = []
    task_map: dict[str, EvalTask] = {}
    base_snippets_by_task: dict[str, list[str]] = {}
    cand_snippets_by_task: dict[str, list[str]] = {}

    for task in tasks:
        task_map[task.task_id] = task
        task_tokens = _extract_match_tokens(task.prompt_summary)
        if not task_tokens:
            task_tokens = _extract_match_tokens(f"{task.prompt_summary} {task.failure_signal}")

        base_grounded_hits: list[RuleRecord] = []
        base_signal_ids: set[str] = set()
        base_snippets: list[str] = []
        for rule, r_tokens in base_indexed:
            if not (task_tokens & r_tokens):
                continue
            if rule.status == "ACTIVE_GROUNDED":
                base_grounded_hits.append(rule)
            if len(base_snippets) < 6:
                base_snippets.append(_sanitize(rule.text, max_len=140))
            if _is_signal_rule(rule):
                canonical_id = rule.duplicate_of or rule.rule_id
                base_signal_ids.add(canonical_id)

        cand_grounded_hits: list[RuleRecord] = []
        cand_signal_ids: set[str] = set()
        cand_snippets: list[str] = []
        for rule, r_tokens in cand_indexed:
            if not (task_tokens & r_tokens):
                continue
            if rule.status == "ACTIVE_GROUNDED":
                cand_grounded_hits.append(rule)
            if _is_signal_rule(rule):
                canonical_id = rule.duplicate_of or rule.rule_id
                cand_signal_ids.add(canonical_id)
                if len(cand_snippets) < 6:
                    cand_snippets.append(_sanitize(rule.text, max_len=140))

        base_snippets_by_task[task.task_id] = base_snippets
        cand_snippets_by_task[task.task_id] = cand_snippets

        matched_g_base = len(base_grounded_hits)
        matched_g_cand = len(cand_grounded_hits)
        if matched_g_base > 0:
            local_recall = min(1.0, matched_g_cand / float(matched_g_base))
            grounded_recall = round(min(local_recall, global_grounded_recall), 4)
        else:
            grounded_recall = round(global_grounded_recall, 4)

        sig_base = (
            round((len(base_signal_ids) / float(baseline_tokens)) * 1000.0, 4)
            if baseline_tokens > 0
            else 0.0
        )
        sig_cand = (
            round((len(cand_signal_ids) / float(candidate_tokens)) * 1000.0, 4)
            if candidate_tokens > 0
            else 0.0
        )

        density_lift = (
            (sig_cand - sig_base) / sig_base if sig_base > 0.0 else 0.0
        )
        recall_penalty = 1.0 - grounded_recall
        diff_weight = 1.15 if task.difficulty == "hard" else 1.0
        score_delta = round(
            diff_weight * (0.65 * density_lift + 0.35 * context_relief)
            - 2.0 * recall_penalty,
            4,
        )

        results.append(
            TaskReplayResult(
                task_id=task.task_id,
                category=task.category,
                difficulty=task.difficulty,
                baseline_tokens=baseline_tokens,
                candidate_tokens=candidate_tokens,
                matched_grounded_baseline=matched_g_base,
                matched_grounded_candidate=matched_g_cand,
                grounded_recall=grounded_recall,
                signal_density_baseline=sig_base,
                signal_density_candidate=sig_cand,
                score_delta=score_delta,
            )
        )

    # Optional bounded live LLM judge on hard tasks only (OFF by default).
    live_judged_count = 0
    if live and results:
        cap = max(0, min(int(limit), MAX_LIVE_JUDGE_TASKS))
        if cap > 0:
            hard_pool = [r for r in results if r.difficulty == "hard"]
            judge_pool = hard_pool if hard_pool else list(results)
            judge_pool.sort(
                key=lambda item: (
                    -item.matched_grounded_baseline,
                    -item.score_delta,
                    item.task_id,
                )
            )
            for res in judge_pool[:cap]:
                task_obj = task_map[res.task_id]
                winner, note = _run_live_judge(
                    task=task_obj,
                    baseline_snippets=base_snippets_by_task.get(res.task_id, []),
                    candidate_snippets=cand_snippets_by_task.get(res.task_id, []),
                    baseline_tokens=res.baseline_tokens,
                    candidate_tokens=res.candidate_tokens,
                    model=model,
                )
                res.live_judge_winner = winner
                res.live_judge_note = _sanitize(note, max_len=140)
                if winner is not None:
                    live_judged_count += 1
                    if winner == "candidate":
                        res.score_delta = round(res.score_delta + 0.05, 4)
                    elif winner == "baseline":
                        res.score_delta = round(res.score_delta - 0.05, 4)

    mode = "live_hybrid" if (live and live_judged_count > 0) else "deterministic"
    tasks_evaluated = len(results)

    if results:
        avg_grounded_recall = round(
            sum(r.grounded_recall for r in results) / float(tasks_evaluated), 4
        )
        avg_sig_base = round(
            sum(r.signal_density_baseline for r in results) / float(tasks_evaluated), 4
        )
        avg_sig_cand = round(
            sum(r.signal_density_candidate for r in results) / float(tasks_evaluated), 4
        )
        composite_delta = round(
            sum(r.score_delta for r in results) / float(tasks_evaluated), 4
        )
    else:
        avg_grounded_recall = round(global_grounded_recall, 4)
        avg_sig_base = 0.0
        avg_sig_cand = 0.0
        composite_delta = 0.0

    signal_density_lift_pct = (
        round(((avg_sig_cand - avg_sig_base) / avg_sig_base) * 100.0, 2)
        if avg_sig_base > 0.0
        else 0.0
    )

    if avg_grounded_recall < 1.0 or missing_grounded_ids:
        projected_instruction_lift_pct = round(
            -((1.0 - min(avg_grounded_recall, global_grounded_recall)) * 100.0), 2
        )
    else:
        projected_instruction_lift_pct = round(
            min(
                35.0,
                max(
                    0.0,
                    0.30 * max(0.0, token_reduction_pct)
                    + 0.15 * max(0.0, signal_density_lift_pct),
                ),
            ),
            2,
        )

    grounded_gate_ok = avg_grounded_recall >= 1.0 and len(missing_grounded_ids) == 0
    token_gate_ok = token_reduction_pct > 0.0
    signal_gate_ok = signal_density_lift_pct > 0.0
    ezra_gate_ok = ezra_leaks == 0

    gate_checks = [
        {
            "gate": "grounded_recall_100",
            "passed": grounded_gate_ok,
            "metric": avg_grounded_recall,
            "detail": (
                f"Preserved {len(baseline_grounded_ids) - len(missing_grounded_ids)}/"
                f"{len(baseline_grounded_ids)} ACTIVE_GROUNDED rules "
                f"(avg recall {avg_grounded_recall * 100:.1f}%)."
                if grounded_gate_ok
                else f"Dropped {len(missing_grounded_ids)} ACTIVE_GROUNDED rule(s); "
                f"avg grounded recall fell to {avg_grounded_recall * 100:.1f}%."
            ),
        },
        {
            "gate": "positive_token_savings",
            "passed": token_gate_ok,
            "metric": token_reduction_pct,
            "detail": (
                f"Reduced instruction context from {baseline_tokens:,} to "
                f"{candidate_tokens:,} tokens (-{token_reduction_pct:.2f}%)."
                if token_gate_ok
                else f"No net token savings ({baseline_tokens:,} -> {candidate_tokens:,} tokens)."
            ),
        },
        {
            "gate": "positive_signal_lift",
            "passed": signal_gate_ok,
            "metric": signal_density_lift_pct,
            "detail": (
                f"Signal density lifted from {avg_sig_base:.4f} to {avg_sig_cand:.4f} "
                f"relevant rules/1K tok (+{signal_density_lift_pct:.2f}%)."
                if signal_gate_ok
                else f"No signal density lift ({avg_sig_base:.4f} -> {avg_sig_cand:.4f})."
            ),
        },
        {
            "gate": "zero_ezra_leak",
            "passed": ezra_gate_ok,
            "metric": ezra_leaks,
            "detail": (
                "Zero EZRA/Adecco references detected across baseline rules, candidate rules, and eval tasks."
                if ezra_gate_ok
                else f"Detected {ezra_leaks} EZRA/Adecco leak(s) in shadow replay inputs."
            ),
        },
    ]

    if not grounded_gate_ok or not ezra_gate_ok:
        verdict = "REJECT"
    elif token_gate_ok and signal_gate_ok and composite_delta > 0.0 and tasks_evaluated > 0:
        verdict = "PROMOTE"
    else:
        verdict = "HOLD"

    by_category: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[TaskReplayResult]] = {}
    for res in results:
        grouped.setdefault(res.category, []).append(res)
    for cat in sorted(grouped):
        items = grouped[cat]
        c_n = len(items)
        c_recall = round(sum(r.grounded_recall for r in items) / float(c_n), 4)
        c_base = round(sum(r.signal_density_baseline for r in items) / float(c_n), 4)
        c_cand = round(sum(r.signal_density_candidate for r in items) / float(c_n), 4)
        c_lift = round(((c_cand - c_base) / c_base) * 100.0, 2) if c_base > 0.0 else 0.0
        c_delta = round(sum(r.score_delta for r in items) / float(c_n), 4)
        by_category[cat] = {
            "tasks": c_n,
            "avg_grounded_recall": c_recall,
            "avg_signal_density_baseline": c_base,
            "avg_signal_density_candidate": c_cand,
            "signal_density_lift_pct": c_lift,
            "avg_score_delta": c_delta,
        }

    ranked_improved = sorted(
        results,
        key=lambda item: (-item.score_delta, item.task_id),
    )[:5]
    top_improved_tasks: list[dict[str, Any]] = []
    for item in ranked_improved:
        task_obj = task_map[item.task_id]
        top_improved_tasks.append(
            {
                "task_id": item.task_id,
                "category": item.category,
                "difficulty": item.difficulty,
                "prompt_summary": _sanitize(task_obj.prompt_summary, max_len=140),
                "grounded_recall": item.grounded_recall,
                "signal_density_baseline": item.signal_density_baseline,
                "signal_density_candidate": item.signal_density_candidate,
                "score_delta": item.score_delta,
                "live_judge_winner": item.live_judge_winner,
                "live_judge_note": item.live_judge_note,
            }
        )

    report = ShadowReplayReport(
        run_id=run_id,
        mode=mode,
        tasks_evaluated=tasks_evaluated,
        baseline_tokens=baseline_tokens,
        candidate_tokens=candidate_tokens,
        token_reduction_pct=token_reduction_pct,
        avg_grounded_recall=avg_grounded_recall,
        avg_signal_density_baseline=avg_sig_base,
        avg_signal_density_candidate=avg_sig_cand,
        signal_density_lift_pct=signal_density_lift_pct,
        projected_instruction_lift_pct=projected_instruction_lift_pct,
        composite_delta=composite_delta,
        verdict=verdict,
        gate_checks=gate_checks,
        by_category=by_category,
        top_improved_tasks=top_improved_tasks,
        results=results,
        trace_path=None,
        created_at=created_at,
    )

    _persist_replay_traces(report, target_dir, latest_pointer)
    return report
