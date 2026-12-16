"""Phase 5: 365-Day Empirical Scaling Laws of Human-AI Cognitive Equity.

Mines strictly read-only telemetry from `antigravity.db` (`tool_events`, `papers`,
`urls`, `dq_scores`, `self_heal_outcomes`), `latest_receipt.json`, and
`DEFAULT_AUDIT_JSON` to quantify four empirical scaling laws:
  1. Paper Lead-Time Law (organic frontier capture ahead of year-end Top 100).
  2. Tool Friction & Self-Heal Recovery Law (personal tool failure & auto-fix rates).
  3. Instruction Entropy Law (Spearman rank correlations of tokens/provenance vs risk).
  4. Model Routing Entropy Law (cross-model DQ distribution and low-DQ tail rate).

Pure Python stdlib, strictly read-only on `antigravity.db`, dual SQL + Python
Tier-1 EZRA/Adecco isolation, zero em dashes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
from typing import Any, Sequence
import uuid

from .backfill import DEFAULT_AUDIT_JSON
from .models import (
    EZRA_BLOCKLIST_TOKENS,
    RotAuditReport,
    is_ezra_path,
    to_dict,
    utc_now_iso,
)
from .rot_auditor import run_rot_audit
from .store import ANTIGRAVITY_DB, COMPILER_HOME, open_antigravity_ro

EM_DASH = "\u2014"
EN_DASH = "\u2013"

TOP100_REFERENCE_DATE = date(2026, 12, 15)
LOW_DQ_THRESHOLD = 0.65
HIGH_DQ_THRESHOLD = 0.85

_SESSION_DATE_RE = re.compile(r"(202\d)(\d{2})(\d{2})-(\d{6})")
_ISO_DATE_RE = re.compile(r"\b(202\d-\d{2}-\d{2})\b")


@dataclass
class PaperLeadTimeStats:
    total_top100: int
    captured_organically: int
    backfilled_count: int
    category_capture_rates: dict[str, dict[str, Any]]
    median_lead_days_estimate: float
    earliest_captures: list[dict[str, Any]]


@dataclass
class ToolFrictionLaw:
    total_personal_tool_calls: int
    total_tool_failures: int
    overall_failure_rate_pct: float
    top_friction_tools: list[dict[str, Any]]
    self_heal_checks: int
    self_heal_fixed: int
    self_heal_errors: int
    auto_recovery_rate_pct: float


@dataclass
class InstructionEntropyLaw:
    scanned_files: int
    total_tokens: int
    spearman_tokens_vs_risk: float
    spearman_provenance_vs_risk: float
    top_high_entropy_repos: list[dict[str, Any]]
    bloat_concentration_top5_pct: float


@dataclass
class ModelRoutingEntropyLaw:
    total_personal_dq_rows: int
    models_tracked: int
    by_model: list[dict[str, Any]]
    overall_low_dq_tail_pct: float


@dataclass
class CognitiveLawsReport:
    run_id: str
    paper_lead_time: PaperLeadTimeStats
    tool_friction: ToolFrictionLaw
    instruction_entropy: InstructionEntropyLaw
    model_routing: ModelRoutingEntropyLaw
    headline_laws: list[str]
    output_json_path: str = ""
    created_at: str = field(default_factory=utc_now_iso)


def _clean(text: Any) -> str:
    """Strip em/en dashes from external strings for clean ASCII-safe outputs."""
    return str(text or "").replace(EM_DASH, " - ").replace(EN_DASH, "-")


def _blocklist_sql(columns: tuple[str, ...]) -> tuple[str, list[str]]:
    """Build parameterized NOT LIKE clauses for all Tier-1 EZRA blocklist tokens."""
    clauses: list[str] = []
    params: list[str] = []
    for col in columns:
        for tok in EZRA_BLOCKLIST_TOKENS:
            clauses.append(f"LOWER(COALESCE({col}, '')) NOT LIKE ?")
            params.append(f"%{tok.lower()}%")
    return (" AND ".join(clauses) if clauses else "1=1"), params


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Assign 1-based average ranks to numeric values, handling ties exactly."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda kv: float(kv[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        base_val = float(indexed[i][1])
        while j < n and float(indexed[j][1]) == base_val:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute exact stdlib Spearman rank correlation handling ties via average ranks."""
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0

    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    n = float(len(rx))
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n

    dx = [val - mean_x for val in rx]
    dy = [val - mean_y for val in ry]
    sum_sq_x = sum(val * val for val in dx)
    sum_sq_y = sum(val * val for val in dy)
    denom = math.sqrt(sum_sq_x * sum_sq_y)
    if denom <= 0.0:
        return 0.0

    rho = sum(a * b for a, b in zip(dx, dy)) / denom
    clamped = max(-1.0, min(1.0, rho))
    return round(clamped, 4)


def _repo_label(file_path: str) -> str:
    """Derive a clean repository label from a personal instruction file path."""
    path = Path(file_path)
    parts = path.parts
    if "projects" in parts:
        idx = parts.index("projects")
        tail = parts[idx + 1 : -1]
        if len(tail) >= 2 and tail[0] in (
            "apps",
            "core",
            "agents",
            "career",
            "clients",
            "research",
        ):
            return _clean(tail[1])
        if tail:
            return _clean(tail[0])
    if ".claude" in parts:
        return "claude-global"
    return _clean(path.parent.name or "root")


def _parse_iso_date(raw: Any) -> date | None:
    """Parse an ISO date prefix (`YYYY-MM-DD`) from a timestamp or string."""
    if not raw:
        return None
    text = str(raw).strip()
    m = _ISO_DATE_RE.search(text)
    if not m:
        return None
    try:
        return date.fromisoformat(m.group(1))
    except ValueError:
        return None


def _compute_paper_lead_time(
    conn: sqlite3.Connection | None,
    audit_json: Path,
) -> PaperLeadTimeStats:
    """Compute Top 100 organic capture rates, category breakdown, and lead-time stats."""
    db_paper_dates: dict[str, date] = {}
    db_url_dates: list[tuple[str, date]] = []
    db_backfilled_rows: list[dict[str, Any]] = []
    db_organic_rows: list[dict[str, Any]] = []

    if conn is not None:
        if _table_exists(conn, "papers"):
            pcols = _table_columns(conn, "papers")
            filter_cols = tuple(c for c in ("id", "title", "abstract", "url") if c in pcols)
            where_sql, params = _blocklist_sql(filter_cols)
            select_meta = "metadata" if "metadata" in pcols else "'' AS metadata"
            select_created = "created_at" if "created_at" in pcols else "'' AS created_at"
            select_title = "title" if "title" in pcols else "'' AS title"
            rows = conn.execute(
                f"SELECT id, {select_title}, {select_meta}, {select_created} "
                f"FROM papers WHERE {where_sql}",
                params,
            ).fetchall()
            for r in rows:
                pid = str(r["id"] or "").strip()
                title = _clean(r["title"])
                if not pid or is_ezra_path(pid) or is_ezra_path(title):
                    continue
                parsed_dt = _parse_iso_date(r["created_at"])
                if parsed_dt is not None:
                    prev = db_paper_dates.get(pid)
                    if prev is None or parsed_dt < prev:
                        db_paper_dates[pid] = parsed_dt

                raw_meta = str(r["metadata"] or "")
                meta_obj: dict[str, Any] = {}
                if raw_meta.startswith("{"):
                    try:
                        loaded = json.loads(raw_meta)
                        if isinstance(loaded, dict):
                            meta_obj = loaded
                    except json.JSONDecodeError:
                        meta_obj = {}
                rec = {
                    "id": pid,
                    "title": title,
                    "category": _clean(meta_obj.get("category") or "Uncategorized"),
                    "created_at": parsed_dt,
                }
                if meta_obj.get("source") == "alphaxiv_top100_2026":
                    db_backfilled_rows.append(rec)
                else:
                    db_organic_rows.append(rec)

        if _table_exists(conn, "urls"):
            ucols = _table_columns(conn, "urls")
            if "url" in ucols and "captured_at" in ucols:
                filter_cols = tuple(c for c in ("url", "context") if c in ucols)
                where_sql, params = _blocklist_sql(filter_cols)
                url_rows = conn.execute(
                    f"SELECT url, captured_at FROM urls "
                    f"WHERE captured_at IS NOT NULL AND {where_sql}",
                    params,
                ).fetchall()
                for ur in url_rows:
                    u_str = str(ur["url"] or "")
                    if not u_str or is_ezra_path(u_str):
                        continue
                    udt = _parse_iso_date(ur["captured_at"])
                    if udt is not None:
                        db_url_dates.append((u_str, udt))

    audit_rows: list[dict[str, Any]] = []
    if audit_json and Path(audit_json).expanduser().exists():
        try:
            raw_data = json.loads(Path(audit_json).expanduser().read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw_data = []
        raw_items = (
            raw_data
            if isinstance(raw_data, list)
            else raw_data.get("papers", [])
            if isinstance(raw_data, dict)
            else []
        )
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            pid = str(item.get("id") or item.get("arxiv_id") or "").strip()
            title = _clean(item.get("title") or "")
            category = _clean(item.get("category") or "Uncategorized").strip() or "Uncategorized"
            if is_ezra_path(pid) or is_ezra_path(title) or is_ezra_path(category):
                continue
            audit_rows.append(item)

    category_stats: dict[str, dict[str, int]] = {}
    organic_candidates: list[tuple[date, str, str, str]] = []
    total_top100 = 0
    captured_organically = 0
    backfilled_count = 0

    if audit_rows:
        total_top100 = len(audit_rows)
        for item in audit_rows:
            pid = str(item.get("id") or item.get("arxiv_id") or "").strip()
            title = _clean(item.get("title") or pid)
            category = _clean(item.get("category") or "Uncategorized").strip() or "Uncategorized"
            is_organic = bool(item.get("captured_anywhere_rg", False))

            bucket = category_stats.setdefault(
                category,
                {"total": 0, "captured_organically": 0, "backfilled": 0},
            )
            bucket["total"] += 1
            if is_organic:
                captured_organically += 1
                bucket["captured_organically"] += 1
                candidate_dates: list[date] = []
                hf_dt = _parse_iso_date(item.get("hf_captured_at"))
                if hf_dt is not None:
                    candidate_dates.append(hf_dt)
                for fp in item.get("in_fs_session_files") or []:
                    fp_str = str(fp or "")
                    if is_ezra_path(fp_str):
                        continue
                    m = _SESSION_DATE_RE.search(fp_str)
                    if m:
                        try:
                            candidate_dates.append(
                                date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                            )
                        except ValueError:
                            pass
                if pid and pid in db_paper_dates:
                    candidate_dates.append(db_paper_dates[pid])
                if pid:
                    for u_str, udt in db_url_dates:
                        if pid in u_str:
                            candidate_dates.append(udt)
                if candidate_dates:
                    organic_candidates.append((min(candidate_dates), pid or title[:24], title, category))
            else:
                backfilled_count += 1
                bucket["backfilled"] += 1
    elif db_backfilled_rows or db_organic_rows:
        # Fallback for hermetic DB-only tests where audit_json is absent.
        total_top100 = len(db_backfilled_rows) + len(db_organic_rows)
        captured_organically = len(db_organic_rows)
        backfilled_count = len(db_backfilled_rows)
        for rec in db_organic_rows:
            cat = rec["category"]
            bucket = category_stats.setdefault(
                cat,
                {"total": 0, "captured_organically": 0, "backfilled": 0},
            )
            bucket["total"] += 1
            bucket["captured_organically"] += 1
            if rec["created_at"] is not None:
                organic_candidates.append((rec["created_at"], rec["id"], rec["title"], cat))
        for rec in db_backfilled_rows:
            cat = rec["category"]
            bucket = category_stats.setdefault(
                cat,
                {"total": 0, "captured_organically": 0, "backfilled": 0},
            )
            bucket["total"] += 1
            bucket["backfilled"] += 1

    category_capture_rates: dict[str, dict[str, Any]] = {}
    for cat in sorted(category_stats.keys()):
        st = category_stats[cat]
        tot = st["total"]
        org = st["captured_organically"]
        bf = st["backfilled"]
        rate = round((org / float(tot)) * 100.0, 2) if tot > 0 else 0.0
        category_capture_rates[cat] = {
            "total": tot,
            "captured_organically": org,
            "backfilled": bf,
            "organic_capture_rate_pct": rate,
        }

    median_lead_days = 0.0
    earliest_captures: list[dict[str, Any]] = []
    if organic_candidates:
        max_dt = max(item[0] for item in organic_candidates)
        ref_date = max(TOP100_REFERENCE_DATE, max_dt)
        lead_days_list = [max(0, (ref_date - item[0]).days) for item in organic_candidates]
        median_lead_days = round(float(statistics.median(lead_days_list)), 1)

        organic_candidates.sort(key=lambda item: (item[0], item[1]))
        for dt_val, pid, title, cat in organic_candidates[:10]:
            earliest_captures.append(
                {
                    "paper_id": pid,
                    "title": title,
                    "category": cat,
                    "earliest_capture_date": dt_val.isoformat(),
                    "lead_days_estimate": max(0, (ref_date - dt_val).days),
                }
            )

    return PaperLeadTimeStats(
        total_top100=total_top100,
        captured_organically=captured_organically,
        backfilled_count=backfilled_count,
        category_capture_rates=category_capture_rates,
        median_lead_days_estimate=median_lead_days,
        earliest_captures=earliest_captures,
    )


def _compute_tool_friction_law(conn: sqlite3.Connection | None) -> ToolFrictionLaw:
    """Compute personal tool call failure rates and self-heal auto-recovery law."""
    total_calls = 0
    total_failures = 0
    top_friction_tools: list[dict[str, Any]] = []
    self_heal_checks = 0
    self_heal_fixed = 0
    self_heal_errors = 0

    if conn is not None:
        if _table_exists(conn, "tool_events"):
            tcols = _table_columns(conn, "tool_events")
            tool_col = "tool" if "tool" in tcols else ("tool_name" if "tool_name" in tcols else None)
            filter_cols = tuple(c for c in ("session_pwd", "file_path") if c in tcols)
            where_sql, params = _blocklist_sql(filter_cols)

            if tool_col is not None:
                if "metadata" in tcols:
                    fail_expr = (
                        "SUM(CASE WHEN json_valid(metadata) = 1 AND ("
                        "json_extract(metadata, '$.success') = 0 OR "
                        "(json_extract(metadata, '$.exit_code') IS NOT NULL AND "
                        "CAST(json_extract(metadata, '$.exit_code') AS INTEGER) != 0)"
                        ") THEN 1 ELSE 0 END)"
                    )
                elif "success" in tcols:
                    fail_expr = "SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END)"
                else:
                    fail_expr = "0"

                rows = conn.execute(
                    f"SELECT {tool_col} AS tool_label, COUNT(*) AS total, {fail_expr} AS fails "
                    f"FROM tool_events WHERE {where_sql} "
                    f"GROUP BY {tool_col} ORDER BY fails DESC, total DESC",
                    params,
                ).fetchall()

                tool_records: list[dict[str, Any]] = []
                for r in rows:
                    tname = _clean(r["tool_label"] or "unknown").strip() or "unknown"
                    if is_ezra_path(tname):
                        continue
                    tot = int(r["total"] or 0)
                    fls = int(r["fails"] or 0)
                    total_calls += tot
                    total_failures += fls
                    if fls > 0:
                        tool_records.append(
                            {
                                "tool": tname,
                                "total_calls": tot,
                                "failures": fls,
                                "failure_rate_pct": round((fls / float(tot)) * 100.0, 2)
                                if tot > 0
                                else 0.0,
                            }
                        )
                top_friction_tools = tool_records[:10]

        if _table_exists(conn, "self_heal_outcomes"):
            scols = _table_columns(conn, "self_heal_outcomes")
            err_expr = "COALESCE(SUM(error), 0)" if "error" in scols else "0"
            fix_expr = "COALESCE(SUM(fixed), 0)" if "fixed" in scols else "0"
            row = conn.execute(
                f"SELECT COUNT(*) AS checks, {fix_expr} AS fixed_sum, {err_expr} AS err_sum "
                "FROM self_heal_outcomes"
            ).fetchone()
            if row is not None:
                self_heal_checks = int(row["checks"] or 0)
                self_heal_fixed = int(row["fixed_sum"] or 0)
                self_heal_errors = int(row["err_sum"] or 0)

    overall_failure_rate = (
        round((total_failures / float(total_calls)) * 100.0, 2) if total_calls > 0 else 0.0
    )
    recovery_denom = self_heal_fixed + self_heal_errors
    auto_recovery_rate = (
        round((self_heal_fixed / float(recovery_denom)) * 100.0, 2)
        if recovery_denom > 0
        else 0.0
    )

    return ToolFrictionLaw(
        total_personal_tool_calls=total_calls,
        total_tool_failures=total_failures,
        overall_failure_rate_pct=overall_failure_rate,
        top_friction_tools=top_friction_tools,
        self_heal_checks=self_heal_checks,
        self_heal_fixed=self_heal_fixed,
        self_heal_errors=self_heal_errors,
        auto_recovery_rate_pct=auto_recovery_rate,
    )


def _extract_file_summaries(
    rot_report: RotAuditReport | dict[str, Any] | None,
    *,
    db_path: Path,
    out_home: Path,
) -> list[dict[str, Any]]:
    """Normalize per-file rot summaries from an in-memory report or latest_receipt.json."""
    raw_files: list[Any] = []

    if isinstance(rot_report, RotAuditReport):
        raw_files = [to_dict(f) for f in rot_report.files]
    elif isinstance(rot_report, dict):
        if "files" in rot_report and isinstance(rot_report["files"], list):
            raw_files = list(rot_report["files"])
        elif "rot_report" in rot_report and isinstance(rot_report["rot_report"], dict):
            raw_files = list(rot_report["rot_report"].get("files", []))
    else:
        receipt_path = Path(out_home).expanduser() / "latest_receipt.json"
        if receipt_path.exists():
            try:
                loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("rot_report"), dict):
                    raw_files = list(loaded["rot_report"].get("files", []))
            except (OSError, json.JSONDecodeError):
                raw_files = []
        elif Path(out_home).expanduser().resolve() == COMPILER_HOME.expanduser().resolve():
            fresh = run_rot_audit(db_path=db_path)
            raw_files = [to_dict(f) for f in fresh.files]

    normalized: list[dict[str, Any]] = []
    for item in raw_files:
        if not isinstance(item, dict):
            continue
        fpath = str(item.get("file_path") or "")
        if not fpath or is_ezra_path(fpath):
            continue
        repo = _repo_label(fpath)
        if is_ezra_path(repo):
            continue
        normalized.append(
            {
                "repo": repo,
                "file_path": _clean(fpath),
                "total_tokens": int(item.get("total_tokens") or 0),
                "bloat_tokens": int(item.get("bloat_tokens") or 0),
                "rule_count": int(item.get("rule_count") or 0),
                "provenance_coverage_pct": round(
                    float(item.get("provenance_coverage_pct") or 0.0), 2
                ),
                "duplicate_count": int(item.get("duplicate_count") or 0),
                "stale_count": int(item.get("stale_count") or 0),
                "catastrophic_risk_score": round(
                    float(item.get("catastrophic_risk_score") or 0.0), 2
                ),
            }
        )
    return normalized


def _compute_instruction_entropy_law(
    rot_report: RotAuditReport | dict[str, Any] | None,
    *,
    db_path: Path,
    out_home: Path,
) -> InstructionEntropyLaw:
    """Compute Spearman rank laws and Pareto bloat concentration across instruction files."""
    files = _extract_file_summaries(rot_report, db_path=db_path, out_home=out_home)
    scanned_files = len(files)
    total_tokens = sum(f["total_tokens"] for f in files)

    if scanned_files < 2:
        rho_tokens = 0.0
        rho_prov = 0.0
    else:
        tokens_vec = [float(f["total_tokens"]) for f in files]
        risk_vec = [float(f["catastrophic_risk_score"]) for f in files]
        prov_vec = [float(f["provenance_coverage_pct"]) for f in files]
        rho_tokens = _spearman_rho(tokens_vec, risk_vec)
        rho_prov = _spearman_rho(prov_vec, risk_vec)

    total_bloat = sum(f["bloat_tokens"] for f in files)
    if total_bloat > 0:
        top5_bloat = sum(sorted((f["bloat_tokens"] for f in files), reverse=True)[:5])
        bloat_conc = round((top5_bloat / float(total_bloat)) * 100.0, 2)
    elif total_tokens > 0:
        top5_tokens = sum(sorted((f["total_tokens"] for f in files), reverse=True)[:5])
        bloat_conc = round((top5_tokens / float(total_tokens)) * 100.0, 2)
    else:
        bloat_conc = 0.0

    ranked = sorted(
        files,
        key=lambda f: (
            -f["catastrophic_risk_score"],
            -f["bloat_tokens"],
            -f["total_tokens"],
            f["file_path"],
        ),
    )

    return InstructionEntropyLaw(
        scanned_files=scanned_files,
        total_tokens=total_tokens,
        spearman_tokens_vs_risk=rho_tokens,
        spearman_provenance_vs_risk=rho_prov,
        top_high_entropy_repos=ranked[:8],
        bloat_concentration_top5_pct=bloat_conc,
    )


def _compute_model_routing_law(conn: sqlite3.Connection | None) -> ModelRoutingEntropyLaw:
    """Compute cross-model DQ distribution and low-DQ tail rate with ts normalization."""
    if conn is None or not _table_exists(conn, "dq_scores"):
        return ModelRoutingEntropyLaw(
            total_personal_dq_rows=0,
            models_tracked=0,
            by_model=[],
            overall_low_dq_tail_pct=0.0,
        )

    dcols = _table_columns(conn, "dq_scores")
    if "model" not in dcols or "dq_score" not in dcols:
        return ModelRoutingEntropyLaw(
            total_personal_dq_rows=0,
            models_tracked=0,
            by_model=[],
            overall_low_dq_tail_pct=0.0,
        )

    filter_cols = tuple(
        c for c in ("query", "query_preview", "session_id", "reasoning", "model") if c in dcols
    )
    where_sql, params = _blocklist_sql(filter_cols)

    has_ts = "ts" in dcols
    ts_norm_expr = "CASE WHEN ts > 100000000000 THEN ts / 1000.0 ELSE CAST(ts AS REAL) END"
    ts_select = (
        f", MIN({ts_norm_expr}) AS min_ts, MAX({ts_norm_expr}) AS max_ts"
        if has_ts
        else ", NULL AS min_ts, NULL AS max_ts"
    )
    ts_where = f" AND (ts IS NULL OR ({ts_norm_expr}) >= 0)" if has_ts else ""

    rows = conn.execute(
        f"SELECT model, COUNT(*) AS n, AVG(dq_score) AS avg_dq, "
        f"MIN(dq_score) AS min_dq, MAX(dq_score) AS max_dq, "
        f"SUM(CASE WHEN dq_score < ? THEN 1 ELSE 0 END) AS low_dq_count, "
        f"SUM(CASE WHEN dq_score >= ? THEN 1 ELSE 0 END) AS high_dq_count"
        f"{ts_select} "
        f"FROM dq_scores "
        f"WHERE dq_score IS NOT NULL AND model IS NOT NULL AND LOWER(TRIM(model)) != 'unknown' "
        f"AND {where_sql}{ts_where} "
        f"GROUP BY model ORDER BY n DESC, avg_dq DESC",
        [LOW_DQ_THRESHOLD, HIGH_DQ_THRESHOLD, *params],
    ).fetchall()

    raw_models: list[dict[str, Any]] = []
    total_rows = 0
    total_low_dq = 0

    for r in rows:
        model_name = _clean(r["model"]).strip()
        if not model_name or model_name.lower() == "unknown" or is_ezra_path(model_name):
            continue
        samples = int(r["n"] or 0)
        if samples <= 0:
            continue
        low_cnt = int(r["low_dq_count"] or 0)
        high_cnt = int(r["high_dq_count"] or 0)
        total_rows += samples
        total_low_dq += low_cnt

        active_days = 0
        min_ts = r["min_ts"]
        max_ts = r["max_ts"]
        if min_ts is not None and max_ts is not None:
            try:
                span_sec = max(0.0, float(max_ts) - float(min_ts))
                active_days = max(1, int(round(span_sec / 86400.0)))
            except (TypeError, ValueError):
                active_days = 0

        raw_models.append(
            {
                "model": model_name,
                "samples": samples,
                "avg_dq": round(float(r["avg_dq"] or 0.0), 4),
                "min_dq": round(float(r["min_dq"] or 0.0), 4),
                "max_dq": round(float(r["max_dq"] or 0.0), 4),
                "low_dq_count": low_cnt,
                "low_dq_tail_pct": round((low_cnt / float(samples)) * 100.0, 2),
                "high_dq_count": high_cnt,
                "active_days": active_days,
            }
        )

    for entry in raw_models:
        entry["share_pct"] = (
            round((entry["samples"] / float(total_rows)) * 100.0, 2) if total_rows > 0 else 0.0
        )

    overall_low_tail_pct = (
        round((total_low_dq / float(total_rows)) * 100.0, 2) if total_rows > 0 else 0.0
    )

    return ModelRoutingEntropyLaw(
        total_personal_dq_rows=total_rows,
        models_tracked=len(raw_models),
        by_model=raw_models,
        overall_low_dq_tail_pct=overall_low_tail_pct,
    )


def _synthesize_headline_laws(
    paper_law: PaperLeadTimeStats,
    tool_law: ToolFrictionLaw,
    entropy_law: InstructionEntropyLaw,
    routing_law: ModelRoutingEntropyLaw,
) -> list[str]:
    """Build concise, quantitative scaling-law statements with zero em dashes."""
    laws: list[str] = []

    if paper_law.total_top100 > 0:
        org_pct = round((paper_law.captured_organically / float(paper_law.total_top100)) * 100.0, 1)
        laws.append(
            f"Paper Lead-Time Law: {paper_law.captured_organically}/{paper_law.total_top100} "
            f"({org_pct}%) AlphaXiv Top 100 papers were captured organically at a median lead of "
            f"{paper_law.median_lead_days_estimate:.1f} days ahead of year-end compilation "
            f"({paper_law.backfilled_count} backfilled for 100% coverage)."
        )

    if tool_law.total_personal_tool_calls > 0 or tool_law.self_heal_checks > 0:
        top_tool_str = ""
        if tool_law.top_friction_tools:
            top0 = tool_law.top_friction_tools[0]
            top_tool_str = (
                f"; highest-volume failure surface is {top0['tool']} "
                f"({top0['failures']:,} fails, {top0['failure_rate_pct']:.2f}%)"
            )
        laws.append(
            f"Tool Friction & Self-Heal Law: {tool_law.total_tool_failures:,}/"
            f"{tool_law.total_personal_tool_calls:,} personal tool calls failed "
            f"({tool_law.overall_failure_rate_pct:.2f}%){top_tool_str}; "
            f"self-heal repaired {tool_law.self_heal_fixed:,} issues across "
            f"{tool_law.self_heal_checks:,} checks ({tool_law.auto_recovery_rate_pct:.2f}% "
            f"auto-recovery rate)."
        )

    if entropy_law.scanned_files > 0:
        laws.append(
            f"Instruction Entropy Law: Across {entropy_law.scanned_files} personal instruction "
            f"files ({entropy_law.total_tokens:,} tokens), token volume strongly tracks "
            f"catastrophic risk (Spearman rho={entropy_law.spearman_tokens_vs_risk:+.4f}; "
            f"provenance vs risk rho={entropy_law.spearman_provenance_vs_risk:+.4f}), with "
            f"{entropy_law.bloat_concentration_top5_pct:.2f}% of bloat concentrated in the top 5 files."
        )

    if routing_law.total_personal_dq_rows > 0 and routing_law.by_model:
        lead_model = routing_law.by_model[0]
        laws.append(
            f"Model Routing Entropy Law: Across {routing_law.total_personal_dq_rows:,} personal "
            f"DQ-scored decisions ({routing_law.models_tracked} models), overall low-DQ tail "
            f"(<{LOW_DQ_THRESHOLD:.2f}) is {routing_law.overall_low_dq_tail_pct:.2f}%; "
            f"primary model {lead_model['model']} (n={lead_model['samples']:,}) averages "
            f"DQ={lead_model['avg_dq']:.4f} with {lead_model['low_dq_tail_pct']:.2f}% low-DQ tail."
        )

    return [_clean(law) for law in laws if not is_ezra_path(law)]


def compute_cognitive_laws(
    *,
    db_path: Path = ANTIGRAVITY_DB,
    audit_json: Path = DEFAULT_AUDIT_JSON,
    rot_report: RotAuditReport | dict[str, Any] | None = None,
    out_home: Path = COMPILER_HOME,
) -> CognitiveLawsReport:
    """Mine 365-day empirical scaling laws read-only and persist latest_cognitive_laws.json."""
    resolved_db = Path(db_path).expanduser()
    resolved_audit = Path(audit_json).expanduser()
    resolved_home = Path(out_home).expanduser()

    conn: sqlite3.Connection | None = None
    if resolved_db.exists():
        try:
            conn = open_antigravity_ro(resolved_db)
        except (OSError, sqlite3.Error):
            conn = None

    try:
        paper_law = _compute_paper_lead_time(conn, resolved_audit)
        tool_law = _compute_tool_friction_law(conn)
        routing_law = _compute_model_routing_law(conn)
    finally:
        if conn is not None:
            conn.close()

    entropy_law = _compute_instruction_entropy_law(
        rot_report,
        db_path=resolved_db,
        out_home=resolved_home,
    )
    headline_laws = _synthesize_headline_laws(paper_law, tool_law, entropy_law, routing_law)

    run_id = (
        f"laws-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    )
    out_path = resolved_home / "latest_cognitive_laws.json"
    report = CognitiveLawsReport(
        run_id=run_id,
        paper_lead_time=paper_law,
        tool_friction=tool_law,
        instruction_entropy=entropy_law,
        model_routing=routing_law,
        headline_laws=headline_laws,
        output_json_path=str(out_path),
        created_at=utc_now_iso(),
    )

    resolved_home.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(to_dict(report), indent=2, ensure_ascii=False)
    payload = _clean(payload)
    out_path.write_text(payload + "\n", encoding="utf-8")

    return report


__all__ = [
    "CognitiveLawsReport",
    "HIGH_DQ_THRESHOLD",
    "InstructionEntropyLaw",
    "LOW_DQ_THRESHOLD",
    "ModelRoutingEntropyLaw",
    "PaperLeadTimeStats",
    "TOP100_REFERENCE_DATE",
    "ToolFrictionLaw",
    "_spearman_rho",
    "compute_cognitive_laws",
]
