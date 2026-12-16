"""SQLite persistence for harness_compiler and read-only access to antigravity.db."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .models import CompileRunReceipt, RotAuditReport, to_dict, utc_now_iso

ANTIGRAVITY_DB = Path.home() / ".agent-core" / "storage" / "antigravity.db"
COMPILER_DB = Path.home() / ".agent-core" / "storage" / "harness_compiler.db"
COMPILER_HOME = Path.home() / ".agent-core" / "harness-compiler"


def open_antigravity_ro(db_path: Path = ANTIGRAVITY_DB) -> sqlite3.Connection:
    """Open antigravity.db strictly read-only via SQLite mode=ro URI."""
    resolved = Path(db_path).expanduser().resolve()
    uri = f"file:{quote(str(resolved), safe='/:')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


class CompilerStore:
    """Dedicated SQLite state store for Sovereign Meta-Harness Compiler runs."""

    def __init__(self, db_path: Path = COMPILER_DB) -> None:
        self.db_path = Path(db_path).expanduser()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def init_schema(self) -> None:
        """Create compiler state tables and indexes idempotently."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS compile_runs (
                    run_id TEXT PRIMARY KEY,
                    run_dir TEXT NOT NULL,
                    passed_verify_before_commit INTEGER NOT NULL,
                    gate_checks_json TEXT NOT NULL,
                    scanned_files INTEGER NOT NULL,
                    total_rules INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    provenance_coverage_pct REAL NOT NULL,
                    prunable_tokens INTEGER NOT NULL,
                    overall_risk_score REAL NOT NULL,
                    eval_task_count INTEGER NOT NULL,
                    skill_count INTEGER NOT NULL,
                    avg_portability REAL NOT NULL,
                    paper_proposal_count INTEGER NOT NULL,
                    report_html_path TEXT,
                    report_md_path TEXT,
                    receipt_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rule_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    rule_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    line_no INTEGER NOT NULL,
                    section TEXT NOT NULL,
                    tokens INTEGER NOT NULL,
                    has_provenance INTEGER NOT NULL,
                    provenance_refs_json TEXT NOT NULL,
                    telemetry_hits INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    duplicate_of TEXT,
                    captured_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_compile_runs_created_at
                    ON compile_runs(created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_rule_snapshots_run_id
                    ON rule_snapshots(run_id);

                CREATE INDEX IF NOT EXISTS idx_rule_snapshots_status
                    ON rule_snapshots(status);
                """
            )

    def record_run(self, receipt: CompileRunReceipt) -> None:
        """Persist a CompileRunReceipt and its rule snapshot."""
        self.init_schema()
        created_at = receipt.created_at or utc_now_iso()
        receipt_dict = to_dict(receipt)
        if not receipt_dict.get("created_at"):
            receipt_dict["created_at"] = created_at

        rot = receipt.rot_report
        ev = receipt.eval_suite
        sk = receipt.skill_report

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO compile_runs (
                    run_id,
                    run_dir,
                    passed_verify_before_commit,
                    gate_checks_json,
                    scanned_files,
                    total_rules,
                    total_tokens,
                    provenance_coverage_pct,
                    prunable_tokens,
                    overall_risk_score,
                    eval_task_count,
                    skill_count,
                    avg_portability,
                    paper_proposal_count,
                    report_html_path,
                    report_md_path,
                    receipt_json,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt.run_id,
                    receipt.run_dir,
                    1 if receipt.passed_verify_before_commit else 0,
                    json.dumps(receipt.gate_checks, ensure_ascii=False),
                    rot.scanned_files,
                    rot.total_rules,
                    rot.total_tokens,
                    rot.provenance_coverage_pct,
                    rot.estimated_prunable_tokens,
                    rot.overall_risk_score,
                    ev.task_count,
                    sk.total_skills,
                    sk.avg_portability,
                    len(receipt.paper_proposals),
                    receipt.report_html_path,
                    receipt.report_md_path,
                    json.dumps(receipt_dict, ensure_ascii=False),
                    created_at,
                ),
            )
            conn.commit()

        self.record_rule_snapshot(receipt.run_id, rot)

    def record_rule_snapshot(self, run_id: str, report: RotAuditReport) -> int:
        """Persist per-rule audit rows for a run idempotently. Returns inserted row count."""
        self.init_schema()
        captured_at = report.generated_at or utc_now_iso()
        rows: list[tuple[Any, ...]] = []
        for file_summary in report.files:
            for rule in file_summary.rules:
                rows.append(
                    (
                        run_id,
                        rule.rule_id,
                        rule.file_path,
                        rule.line_no,
                        rule.section,
                        rule.tokens,
                        1 if rule.has_provenance else 0,
                        json.dumps(rule.provenance_refs, ensure_ascii=False),
                        rule.telemetry_hits,
                        rule.status,
                        rule.duplicate_of,
                        captured_at,
                    )
                )

        with self._connect() as conn:
            conn.execute("DELETE FROM rule_snapshots WHERE run_id = ?", (run_id,))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO rule_snapshots (
                        run_id,
                        rule_id,
                        file_path,
                        line_no,
                        section,
                        tokens,
                        has_provenance,
                        provenance_refs_json,
                        telemetry_hits,
                        status,
                        duplicate_of,
                        captured_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()
        return len(rows)

    def list_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        """Return recent compile run summaries ordered newest first."""
        if not self.db_path.exists():
            return []
        self.init_schema()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT
                    run_id,
                    run_dir,
                    passed_verify_before_commit,
                    gate_checks_json,
                    scanned_files,
                    total_rules,
                    total_tokens,
                    provenance_coverage_pct,
                    prunable_tokens,
                    overall_risk_score,
                    eval_task_count,
                    skill_count,
                    avg_portability,
                    paper_proposal_count,
                    report_html_path,
                    report_md_path,
                    created_at
                FROM compile_runs
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            )
            results: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                item = dict(row)
                item["passed_verify_before_commit"] = bool(item["passed_verify_before_commit"])
                try:
                    item["gate_checks"] = json.loads(item.pop("gate_checks_json"))
                except (ValueError, TypeError):
                    item["gate_checks"] = []
                results.append(item)
            return results

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch full stored receipt JSON dict for a specific run_id."""
        if not self.db_path.exists():
            return None
        self.init_schema()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT receipt_json FROM compile_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            return json.loads(row["receipt_json"])

    def list_rule_snapshots(self, run_id: str) -> list[dict[str, Any]]:
        """Return stored rule snapshot rows for a given run_id."""
        if not self.db_path.exists():
            return []
        self.init_schema()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                SELECT
                    run_id,
                    rule_id,
                    file_path,
                    line_no,
                    section,
                    tokens,
                    has_provenance,
                    provenance_refs_json,
                    telemetry_hits,
                    status,
                    duplicate_of,
                    captured_at
                FROM rule_snapshots
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            )
            items: list[dict[str, Any]] = []
            for row in cursor.fetchall():
                entry = dict(row)
                entry["has_provenance"] = bool(entry["has_provenance"])
                try:
                    entry["provenance_refs"] = json.loads(entry.pop("provenance_refs_json"))
                except (ValueError, TypeError):
                    entry["provenance_refs"] = []
                items.append(entry)
            return items
