"""Personal Trajectory Eval Suite and Freehand Harness Meter (arXiv:2612.02442).

Builds a non-EZRA, secret-scrubbed personal benchmark suite stratified across
four empirical trajectory buckets from local antigravity.db telemetry:
  1. error_recovery: recurring operational and coding error patterns
  2. low_dq_reasoning: real queries where historical DQ score < 0.65
  3. session_completion: abandoned, partial, or struggled workflows
  4. golden_anchor: high-DQ calibration cases (>= 0.85) for regression guarding

Also computes the empirical multi-model DQ routing matrix and the Freehand
Harness Meter (shell + memory + instruction overhead + self-heal telemetry).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness_compiler.models import (
    EvalTask,
    FreehandMeter,
    ModelRoutingStats,
    PersonalEvalSuite,
    is_ezra_path,
    to_dict,
)
from harness_compiler.store import (
    ANTIGRAVITY_DB,
    COMPILER_HOME,
    open_antigravity_ro,
)

SHELL_TOOLS: tuple[str, ...] = ("Bash", "Read", "Edit", "Write", "Grep", "Glob")
FREEHAND_CONTEXT_WINDOW_TOKENS: float = 128000.0
FREEHAND_TARGET_INSTRUCTION_TOKENS: int = 3000
FREEHAND_MAX_REDUCTION_PCT: float = 95.0

_BUCKET_ORDER: tuple[str, ...] = (
    "error_recovery",
    "low_dq_reasoning",
    "session_completion",
    "golden_anchor",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]*"),
    re.compile(r"\bBearer\s+"),
    re.compile(r"\bbearer\s+[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE),
    re.compile(r"api_key", re.IGNORECASE),
    re.compile(r"api_secret", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])(ghp_|gho_|github_pat_|xoxb-|xoxp-|AIza)[A-Za-z0-9_-]+"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)

_NOISE_PREFIXES: tuple[str, ...] = (
    "[suggestion mode:",
    "<teammate-message",
    "<command-name>",
    "<command-message>",
    "<local-command-",
    "<system-reminder>",
)


def contains_secret(text: str | None) -> bool:
    """Return True if text appears to contain an API key, token, or credential."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _SECRET_PATTERNS)


def _is_safe_text(*parts: Any) -> bool:
    """Return True only when no part matches EZRA isolation or secret patterns."""
    for part in parts:
        if part is None:
            continue
        text = str(part)
        if not text:
            continue
        if is_ezra_path(text) or contains_secret(text):
            return False
    return True


def _clean_text(text: Any, max_len: int = 240) -> str:
    """Normalize whitespace, remove em dashes, and truncate cleanly."""
    if text is None:
        return ""
    cleaned = str(text)
    cleaned = cleaned.replace("\u2014", " - ").replace("\u2013", "-")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if max_len > 3 and len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def _is_noise_prompt(text: str) -> bool:
    """Filter internal harness envelopes and terminal box-drawing banners."""
    stripped = text.strip()
    if not stripped:
        return True
    lowered = stripped.lower()
    if any(lowered.startswith(prefix) for prefix in _NOISE_PREFIXES):
        return True
    if stripped[0] in ("\u256d", "\u250c", "\u2502", "\u2570", "\u2514", "\u2500"):
        return True
    box_chars = sum(1 for ch in stripped if "\u2500" <= ch <= "\u257f")
    if box_chars >= 8 and (box_chars / max(1, len(stripped))) >= 0.2:
        return True
    return False


def _canonical_key(text: str) -> str:
    """Build a normalized deduplication fingerprint for prompt/intent text."""
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return norm[:120]


def _make_task_id(prefix: str, source: str, category: str, seed: str) -> str:
    """Generate a deterministic short task identifier."""
    digest = hashlib.sha256(f"{source}|{category}|{seed}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _format_timestamp(raw: Any) -> str:
    """Convert Unix epoch seconds/ms or date string into a clean UTC string."""
    if raw is None:
        return ""
    if isinstance(raw, (int, float)):
        ts_val = float(raw)
        if ts_val <= 0:
            return ""
        if ts_val > 1e11:
            ts_val /= 1000.0
        try:
            return datetime.fromtimestamp(ts_val, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        except (OverflowError, OSError, ValueError):
            return ""
    text = _clean_text(raw, max_len=64)
    if text.isdigit():
        return _format_timestamp(int(text))
    return text


def _extract_primary_model(raw_models: Any) -> str:
    """Extract the dominant model name from session_outcomes.models_used."""
    if raw_models is None:
        return "unknown"
    text = str(raw_models).strip()
    if not text or text == "{}":
        return "unknown"
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        cleaned = _clean_text(text, max_len=48)
        return cleaned if cleaned and _is_safe_text(cleaned) else "unknown"

    if isinstance(parsed, dict) and parsed:
        ranked = sorted(
            (
                (str(k).strip(), float(v) if isinstance(v, (int, float)) else 0.0)
                for k, v in parsed.items()
                if str(k).strip()
            ),
            key=lambda item: (-item[1], item[0]),
        )
        if ranked and _is_safe_text(ranked[0][0]):
            return ranked[0][0]
        return "unknown"
    if isinstance(parsed, list) and parsed:
        first = str(parsed[0]).strip()
        return first if first and _is_safe_text(first) else "unknown"
    if isinstance(parsed, str) and parsed.strip():
        candidate = parsed.strip()
        return candidate if _is_safe_text(candidate) else "unknown"
    return "unknown"


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    """Return True if a SQLite table exists in the given connection."""
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table_name,),
        ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    """Return the set of column names for a SQLite table, or empty set."""
    if not _table_exists(conn, table_name):
        return set()
    try:
        rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
        return {str(row[1]) for row in rows}
    except sqlite3.Error:
        return set()


def _safe_count(conn: sqlite3.Connection, table_name: str) -> int:
    """Return row count of table_name, or 0 if missing/unreadable."""
    if not _table_exists(conn, table_name):
        return 0
    try:
        row = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
        return int(row[0]) if row and row[0] is not None else 0
    except sqlite3.Error:
        return 0


def _compute_cage_reduction_pct(instruction_tokens: int) -> float:
    """Compute recommended instruction-cage reduction percentage toward 3,000 tokens."""
    tokens = max(0, int(instruction_tokens))
    if tokens <= FREEHAND_TARGET_INSTRUCTION_TOKENS:
        return 0.0
    excess_pct = ((tokens - FREEHAND_TARGET_INSTRUCTION_TOKENS) / float(tokens)) * 100.0
    return round(min(FREEHAND_MAX_REDUCTION_PCT, excess_pct), 1)


def _interleave_by_model(tasks: list[EvalTask]) -> list[EvalTask]:
    """Round-robin tasks across historical_model while preserving within-model order."""
    if len(tasks) <= 1:
        return tasks
    buckets: dict[str, list[EvalTask]] = defaultdict(list)
    model_order: list[str] = []
    for task in tasks:
        key = task.historical_model or "unknown"
        if key not in buckets:
            model_order.append(key)
        buckets[key].append(task)

    interleaved: list[EvalTask] = []
    idx = 0
    while True:
        added = False
        for model_name in model_order:
            group = buckets[model_name]
            if idx < len(group):
                interleaved.append(group[idx])
                added = True
        if not added:
            break
        idx += 1
    return interleaved


def _stratify_buckets(
    candidates_by_bucket: dict[str, list[EvalTask]],
    max_tasks: int,
) -> list[EvalTask]:
    """Select up to max_tasks stratified evenly across the 4 eval buckets."""
    if max_tasks <= 0:
        return []

    base_quota = max_tasks // len(_BUCKET_ORDER)
    remainder = max_tasks % len(_BUCKET_ORDER)
    quotas: dict[str, int] = {}
    for idx, bucket in enumerate(_BUCKET_ORDER):
        quotas[bucket] = base_quota + (1 if idx < remainder else 0)

    selected: dict[str, list[EvalTask]] = {bucket: [] for bucket in _BUCKET_ORDER}
    cursors: dict[str, int] = {bucket: 0 for bucket in _BUCKET_ORDER}

    for bucket in _BUCKET_ORDER:
        pool = candidates_by_bucket.get(bucket, [])
        take = min(quotas[bucket], len(pool))
        selected[bucket].extend(pool[:take])
        cursors[bucket] = take

    remaining_slots = max_tasks - sum(len(items) for items in selected.values())
    while remaining_slots > 0:
        progressed = False
        for bucket in _BUCKET_ORDER:
            if remaining_slots <= 0:
                break
            pool = candidates_by_bucket.get(bucket, [])
            pos = cursors[bucket]
            if pos < len(pool):
                selected[bucket].append(pool[pos])
                cursors[bucket] = pos + 1
                remaining_slots -= 1
                progressed = True
        if not progressed:
            break

    combined: list[EvalTask] = []
    for bucket in _BUCKET_ORDER:
        combined.extend(selected[bucket])
    return combined


def build_model_routing_matrix(conn: sqlite3.Connection) -> list[ModelRoutingStats]:
    """Aggregate empirical DQ statistics per model from dq_scores."""
    cols = _table_columns(conn, "dq_scores")
    if not {"model", "dq_score"}.issubset(cols):
        return []

    query = """
        SELECT
            TRIM(model) AS model_name,
            COUNT(*) AS samples,
            AVG(dq_score) AS avg_dq,
            MIN(dq_score) AS min_dq,
            MAX(dq_score) AS max_dq
        FROM dq_scores
        WHERE dq_score IS NOT NULL
          AND model IS NOT NULL
          AND TRIM(model) != ''
          AND LOWER(TRIM(model)) != 'unknown'
        GROUP BY TRIM(model)
        ORDER BY samples DESC, model_name ASC
    """
    try:
        rows = conn.execute(query).fetchall()
    except sqlite3.Error:
        return []

    matrix: list[ModelRoutingStats] = []
    for row in rows:
        model_name = _clean_text(row[0], max_len=64)
        if not model_name or not _is_safe_text(model_name):
            continue
        matrix.append(
            ModelRoutingStats(
                model=model_name,
                samples=int(row[1]),
                avg_dq=round(float(row[2]), 3),
                min_dq=round(float(row[3]), 3),
                max_dq=round(float(row[4]), 3),
            )
        )
    return matrix


def _extract_error_recovery_tasks(conn: sqlite3.Connection) -> list[EvalTask]:
    """Bucket A: recurring operational and coding failure modes from error_patterns."""
    cols = _table_columns(conn, "error_patterns")
    if "error_type" not in cols:
        return []

    select_parts = [
        "id" if "id" in cols else "NULL AS id",
        "error_type",
        "context" if "context" in cols else "'' AS context",
        "solution" if "solution" in cols else "'' AS solution",
        "success_rate" if "success_rate" in cols else "NULL AS success_rate",
        "occurrences" if "occurrences" in cols else "1 AS occurrences",
        "last_seen" if "last_seen" in cols else "'' AS last_seen",
        "created_at" if "created_at" in cols else "'' AS created_at",
    ]
    order_clause = (
        "COALESCE(occurrences, 0) DESC, error_type ASC"
        + (", id ASC" if "id" in cols else "")
    )
    sql = f"SELECT {', '.join(select_parts)} FROM error_patterns ORDER BY {order_clause}"
    try:
        rows = conn.execute(sql).fetchall()
    except sqlite3.Error:
        return []

    tasks: list[EvalTask] = []
    seen_keys: set[str] = set()
    for row in rows:
        row_id, error_type, context, solution, success_rate, occurrences, last_seen, created_at = row
        if not _is_safe_text(row_id, error_type, context, solution):
            continue

        clean_type = _clean_text(error_type, max_len=64)
        if not clean_type:
            continue

        clean_context = _clean_text(context, max_len=160)
        clean_solution = _clean_text(solution, max_len=120)
        detail = clean_context or clean_solution
        if detail:
            summary = _clean_text(
                f"Prevent and recover from recurring '{clean_type}' error: {detail}",
                max_len=240,
            )
        else:
            summary = f"Prevent and recover from recurring '{clean_type}' failure mode"

        dedup_key = _canonical_key(f"{clean_type} {detail[:80]}")
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        occ_int = int(occurrences) if occurrences is not None else 1
        difficulty = "hard" if occ_int >= 500 else "medium"
        if success_rate is not None:
            sr_val = round(float(success_rate), 3)
            signal = f"recurring_error:{clean_type} (occurrences={occ_int}, success_rate={sr_val})"
        else:
            signal = f"recurring_error:{clean_type} (occurrences={occ_int})"

        ts_str = _format_timestamp(last_seen) or _format_timestamp(created_at)
        seed = f"{row_id or ''}|{clean_type}|{dedup_key}"
        tasks.append(
            EvalTask(
                task_id=_make_task_id("err", "error_patterns", "error_recovery", seed),
                source="error_patterns",
                category="error_recovery",
                prompt_summary=summary,
                difficulty=difficulty,
                historical_model="multi-model",
                historical_dq=None,
                failure_signal=signal,
                created_at=ts_str,
            )
        )
    return tasks


def _extract_dq_tasks(
    conn: sqlite3.Connection,
    *,
    category: str,
    prefix: str,
    difficulty: str,
    where_clause: str,
    order_clause: str,
    seen_prompts: set[str],
) -> list[EvalTask]:
    """Extract low-DQ or golden-anchor tasks from dq_scores."""
    cols = _table_columns(conn, "dq_scores")
    if not {"query", "dq_score"}.issubset(cols):
        return []

    select_parts = [
        "query",
        "model" if "model" in cols else "'unknown' AS model",
        "dq_score",
        "reasoning" if "reasoning" in cols else "'' AS reasoning",
        "ts" if "ts" in cols else "NULL AS ts",
    ]
    id_tiebreak = ", id ASC" if "id" in cols else ""
    sql = (
        f"SELECT {', '.join(select_parts)} FROM dq_scores "
        f"WHERE dq_score IS NOT NULL AND query IS NOT NULL "
        f"AND LENGTH(TRIM(query)) >= 25 AND ({where_clause}) "
        f"ORDER BY {order_clause}{id_tiebreak}"
    )
    try:
        cursor = conn.execute(sql)
    except sqlite3.Error:
        return []

    tasks: list[EvalTask] = []
    per_model_counts: dict[str, int] = defaultdict(int)
    for row in cursor:
        query_text, model_raw, dq_val, reasoning, ts_raw = row
        model_name = _clean_text(model_raw, max_len=48) or "unknown"
        if per_model_counts[model_name] >= 100:
            continue
        if not _is_safe_text(query_text, model_raw, reasoning):
            continue
        raw_str = str(query_text)
        if _is_noise_prompt(raw_str):
            continue

        cleaned_query = _clean_text(raw_str, max_len=240)
        if len(cleaned_query) < 25:
            continue

        dedup_key = _canonical_key(cleaned_query)
        if not dedup_key or dedup_key in seen_prompts:
            continue
        seen_prompts.add(dedup_key)

        dq_rounded = round(float(dq_val), 3)
        if category == "low_dq_reasoning":
            reason_snippet = _clean_text(reasoning, max_len=100)
            if reason_snippet:
                signal = f"low_dq={dq_rounded:.3f} model={model_name}: {reason_snippet}"
            else:
                signal = f"low_dq={dq_rounded:.3f} model={model_name}"
        else:
            signal = f"golden_anchor dq={dq_rounded:.3f} model={model_name}"

        per_model_counts[model_name] += 1
        tasks.append(
            EvalTask(
                task_id=_make_task_id(prefix, "dq_scores", category, dedup_key),
                source="dq_scores",
                category=category,
                prompt_summary=cleaned_query,
                difficulty=difficulty,
                historical_model=model_name,
                historical_dq=dq_rounded,
                failure_signal=signal,
                created_at=_format_timestamp(ts_raw),
            )
        )
    return _interleave_by_model(tasks)


def _extract_session_completion_tasks(
    conn: sqlite3.Connection,
    seen_prompts: set[str],
) -> list[EvalTask]:
    """Bucket C: abandoned, partial, or struggled workflows from session_outcomes."""
    cols = _table_columns(conn, "session_outcomes")
    if not {"intent", "outcome"}.issubset(cols):
        return []

    select_parts = [
        "session_id" if "session_id" in cols else "'' AS session_id",
        "intent",
        "outcome",
        "models_used" if "models_used" in cols else "'' AS models_used",
        "messages" if "messages" in cols else "NULL AS messages",
        "tools" if "tools" in cols else "NULL AS tools",
        "date" if "date" in cols else "'' AS date",
        "timestamp" if "timestamp" in cols else "'' AS timestamp",
    ]
    order_parts = [
        "CASE LOWER(outcome) WHEN 'struggled' THEN 0 WHEN 'abandoned' THEN 1 ELSE 2 END ASC",
    ]
    if "tools" in cols:
        order_parts.append("COALESCE(tools, 0) DESC")
    if "messages" in cols:
        order_parts.append("COALESCE(messages, 0) DESC")
    if "id" in cols:
        order_parts.append("id ASC")

    sql = (
        f"SELECT {', '.join(select_parts)} FROM session_outcomes "
        "WHERE LOWER(outcome) IN ('abandoned', 'partial', 'struggled') "
        "AND intent IS NOT NULL AND LENGTH(TRIM(intent)) >= 15 "
        f"ORDER BY {', '.join(order_parts)}"
    )
    try:
        cursor = conn.execute(sql)
    except sqlite3.Error:
        return []

    tasks: list[EvalTask] = []
    for row in cursor:
        if len(tasks) >= 240:
            break
        session_id, intent, outcome, models_used, messages, tools, date_val, ts_val = row
        if not _is_safe_text(session_id, intent, models_used):
            continue
        raw_intent = str(intent)
        if _is_noise_prompt(raw_intent):
            continue

        cleaned_intent = _clean_text(raw_intent, max_len=240)
        if len(cleaned_intent) < 15:
            continue

        dedup_key = _canonical_key(cleaned_intent)
        if not dedup_key or dedup_key in seen_prompts:
            continue
        seen_prompts.add(dedup_key)

        outcome_l = str(outcome).strip().lower()
        difficulty = "hard" if outcome_l in ("struggled", "abandoned") else "medium"
        model_name = _extract_primary_model(models_used)

        meta_bits: list[str] = []
        if messages is not None:
            meta_bits.append(f"messages={int(messages)}")
        if tools is not None:
            meta_bits.append(f"tools={int(tools)}")
        if meta_bits:
            signal = f"session_{outcome_l} ({', '.join(meta_bits)})"
        else:
            signal = f"session_{outcome_l}"

        created = _format_timestamp(date_val) or _format_timestamp(ts_val)
        tasks.append(
            EvalTask(
                task_id=_make_task_id("ses", "session_outcomes", "session_completion", dedup_key),
                source="session_outcomes",
                category="session_completion",
                prompt_summary=cleaned_intent,
                difficulty=difficulty,
                historical_model=model_name,
                historical_dq=None,
                failure_signal=signal,
                created_at=created,
            )
        )
    return tasks


def extract_personal_eval_tasks(
    conn: sqlite3.Connection,
    max_tasks: int = 60,
) -> list[EvalTask]:
    """Extract stratified, non-EZRA, secret-scrubbed personal eval tasks."""
    if max_tasks <= 0:
        return []

    seen_prompts: set[str] = set()
    error_tasks = _extract_error_recovery_tasks(conn)
    low_dq_tasks = _extract_dq_tasks(
        conn,
        category="low_dq_reasoning",
        prefix="ldq",
        difficulty="hard",
        where_clause="dq_score < 0.65",
        order_clause="dq_score ASC, LENGTH(query) DESC",
        seen_prompts=seen_prompts,
    )
    session_tasks = _extract_session_completion_tasks(conn, seen_prompts)
    golden_tasks = _extract_dq_tasks(
        conn,
        category="golden_anchor",
        prefix="gld",
        difficulty="medium",
        where_clause="dq_score >= 0.85",
        order_clause="dq_score DESC, LENGTH(query) DESC",
        seen_prompts=seen_prompts,
    )

    candidates = {
        "error_recovery": error_tasks,
        "low_dq_reasoning": low_dq_tasks,
        "session_completion": session_tasks,
        "golden_anchor": golden_tasks,
    }
    stratified = _stratify_buckets(candidates, max_tasks=max_tasks)
    stratified.sort(key=lambda task: task.task_id)
    return stratified


def compute_freehand_meter(
    conn: sqlite3.Connection,
    instruction_tokens: int = 0,
) -> FreehandMeter:
    """Compute the arXiv:2612.02442 Freehand Harness Meter over local telemetry."""
    shell_tool_calls = 0
    tool_cols = _table_columns(conn, "tool_events")
    if tool_cols:
        try:
            if "tool" in tool_cols:
                placeholders = ", ".join("?" for _ in SHELL_TOOLS)
                row = conn.execute(
                    f"SELECT COUNT(*) FROM tool_events WHERE tool IN ({placeholders})",
                    SHELL_TOOLS,
                ).fetchone()
                shell_tool_calls = int(row[0]) if row and row[0] is not None else 0
            else:
                shell_tool_calls = _safe_count(conn, "tool_events")
        except sqlite3.Error:
            shell_tool_calls = 0

    memory_items = (
        _safe_count(conn, "papers")
        + _safe_count(conn, "findings")
        + _safe_count(conn, "sessions")
    )

    auto_fix_count = 0
    self_heal_checks = 0
    heal_cols = _table_columns(conn, "self_heal_outcomes")
    if heal_cols:
        try:
            if "fixed" in heal_cols:
                row = conn.execute(
                    "SELECT COALESCE(SUM(fixed), 0), COUNT(*) FROM self_heal_outcomes"
                ).fetchone()
                if row:
                    auto_fix_count = int(row[0] or 0)
                    self_heal_checks = int(row[1] or 0)
            else:
                self_heal_checks = _safe_count(conn, "self_heal_outcomes")
        except sqlite3.Error:
            auto_fix_count = 0
            self_heal_checks = 0

    tokens = max(0, int(instruction_tokens))
    overhead_ratio = round(tokens / FREEHAND_CONTEXT_WINDOW_TOKENS, 4)
    cage_reduction_pct = _compute_cage_reduction_pct(tokens)

    return FreehandMeter(
        shell_tool_calls=shell_tool_calls,
        memory_items=memory_items,
        instruction_tokens=tokens,
        instruction_overhead_ratio=overhead_ratio,
        auto_fix_count=auto_fix_count,
        self_heal_checks=self_heal_checks,
        recommended_cage_reduction_pct=cage_reduction_pct,
    )


def write_eval_suite_jsonl(tasks: list[EvalTask], out_path: Path) -> Path:
    """Write deterministic, EZRA-free, secret-scrubbed EvalTask JSONL sorted by task_id."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    safe_tasks: list[EvalTask] = []
    for task in sorted(tasks, key=lambda item: item.task_id):
        if not _is_safe_text(
            task.task_id,
            task.source,
            task.category,
            task.prompt_summary,
            task.difficulty,
            task.historical_model,
            task.failure_signal,
            task.created_at,
        ):
            continue
        safe_tasks.append(task)

    lines: list[str] = []
    for task in safe_tasks:
        payload = to_dict(task)
        for key, value in list(payload.items()):
            if isinstance(value, str):
                payload[key] = value.replace("\u2014", " - ")
        lines.append(json.dumps(payload, ensure_ascii=True, sort_keys=True))

    content = ("\n".join(lines) + "\n") if lines else ""
    target.write_text(content, encoding="utf-8")
    return target


def build_personal_eval_suite(
    db_path: Path = ANTIGRAVITY_DB,
    out_path: Path | None = None,
    instruction_tokens: int = 0,
    max_tasks: int = 60,
) -> PersonalEvalSuite:
    """Build and persist the Personal Trajectory Eval Suite and Freehand Meter."""
    resolved_db = Path(db_path)
    resolved_out = (
        Path(out_path)
        if out_path is not None
        else COMPILER_HOME / "eval_suites" / "personal_eval_suite.jsonl"
    )
    tokens = max(0, int(instruction_tokens))

    if not resolved_db.exists():
        model_matrix: list[ModelRoutingStats] = []
        tasks: list[EvalTask] = []
        freehand_meter = FreehandMeter(
            shell_tool_calls=0,
            memory_items=0,
            instruction_tokens=tokens,
            instruction_overhead_ratio=round(tokens / FREEHAND_CONTEXT_WINDOW_TOKENS, 4),
            auto_fix_count=0,
            self_heal_checks=0,
            recommended_cage_reduction_pct=_compute_cage_reduction_pct(tokens),
        )
    else:
        conn = open_antigravity_ro(resolved_db)
        try:
            model_matrix = build_model_routing_matrix(conn)
            tasks = extract_personal_eval_tasks(conn, max_tasks=max_tasks)
            freehand_meter = compute_freehand_meter(conn, instruction_tokens=tokens)
        finally:
            conn.close()

    written_path = write_eval_suite_jsonl(tasks, resolved_out)

    by_category: dict[str, int] = {}
    for task in tasks:
        by_category[task.category] = by_category.get(task.category, 0) + 1
    by_category = dict(sorted(by_category.items()))

    return PersonalEvalSuite(
        suite_path=str(written_path),
        task_count=len(tasks),
        by_category=by_category,
        model_matrix=model_matrix,
        freehand_meter=freehand_meter,
        tasks=tasks,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
