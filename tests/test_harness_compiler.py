"""Comprehensive unit and integration tests for the Sovereign Meta-Harness Compiler.

Covers all five pillars using isolated tmp_path fixtures (never touches real user
CLAUDE.md, AGENTS.md, skills, or ~/.agent-core/storage/antigravity.db):
1. Core contracts, Tier-1 EZRA isolation, read-only store, CompilerStore persistence
2. Anti-Rot Auditor (arXiv:2608.11095): discovery, rule parsing, provenance, telemetry,
   duplicates, risk scoring, non-destructive candidate diff
3. Personal Trajectory Eval Suite & Freehand Meter (arXiv:2612.02442): routing matrix,
   stratified tasks, EZRA & secret scrubbing, Freehand meter, JSONL output
4. SkillOS Cross-Backbone Skill Curator (arXiv:2605.06614): discovery, portability
   scoring, vendor-lock signals, overlap detection, action classification
5. Top 100 Backfill: dry-run, INSERT OR IGNORE idempotency, preservation of existing rows
6. Meta-Harness Outer Loop (arXiv:2603.28052), Verify-Before-Commit gates
   (arXiv:2601.05918), Black Amethyst HTML & Markdown rendering (zero em dashes),
   and CLI subprocess smoke tests.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from harness_compiler.backfill import backfill_top100
from harness_compiler.dashboard import render_html_dashboard, render_markdown_report
from harness_compiler.meta_loop import (
    compile_harness,
    evaluate_verify_before_commit_gates,
    generate_paper_bridge_proposals,
)
from harness_compiler.models import (
    CompileRunReceipt,
    EvalTask,
    FileRotSummary,
    FreehandMeter,
    ModelRoutingStats,
    PaperBridgeProposal,
    PersonalEvalSuite,
    RotAuditReport,
    RuleRecord,
    SkillAuditEntry,
    SkillCurationReport,
    estimate_tokens,
    is_ezra_path,
    to_dict,
)
from harness_compiler.personal_eval import (
    build_model_routing_matrix,
    build_personal_eval_suite,
    compute_freehand_meter,
    extract_personal_eval_tasks,
    write_eval_suite_jsonl,
)
from harness_compiler.rot_auditor import (
    cross_reference_telemetry,
    discover_instruction_files,
    parse_rules,
    run_rot_audit,
    write_candidate_diff,
)
from harness_compiler import shadow_replay as shadow_replay_mod
from harness_compiler.shadow_replay import (
    ShadowReplayReport,
    TaskReplayResult,
    build_candidate_rules,
    run_shadow_replay,
)
from harness_compiler.skill_curator import (
    audit_skill_file,
    discover_skill_files,
    run_skill_curation,
)
from harness_compiler.store import CompilerStore, open_antigravity_ro

EM_DASH = "\u2014"
REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Synthetic isolated fixtures matching the real antigravity.db schema
# ---------------------------------------------------------------------------


def _create_synthetic_antigravity_db(db_path: Path) -> Path:
    """Create an isolated SQLite database with the full antigravity.db schema."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE papers (
            id TEXT PRIMARY KEY,
            title TEXT,
            authors TEXT,
            abstract TEXT,
            url TEXT,
            relevance INTEGER,
            applied INTEGER DEFAULT 0,
            session_ids TEXT,
            metadata TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            topic TEXT,
            status TEXT DEFAULT 'active',
            project TEXT,
            started_at TEXT,
            archived_at TEXT,
            transcript_tokens INTEGER,
            finding_count INTEGER DEFAULT 0,
            url_count INTEGER DEFAULT 0,
            metadata TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE urls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
            url TEXT NOT NULL,
            tier INTEGER CHECK (tier BETWEEN 1 AND 3),
            category TEXT,
            source TEXT,
            context TEXT,
            relevance INTEGER,
            captured_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(session_id, url)
        );

        CREATE TABLE findings (
            id TEXT PRIMARY KEY,
            session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
            content TEXT NOT NULL,
            type TEXT NOT NULL,
            evidence TEXT,
            confidence REAL,
            derived_from TEXT,
            enables TEXT,
            project TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE session_outcomes (
            id TEXT PRIMARY KEY,
            session_id TEXT,
            intent TEXT NOT NULL,
            outcome TEXT,
            quality REAL,
            model_efficiency REAL,
            models_used TEXT,
            date TEXT,
            messages INTEGER,
            tools INTEGER,
            timestamp TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE dq_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts INTEGER NOT NULL,
            query TEXT,
            complexity REAL,
            model TEXT,
            dq_score REAL,
            validity REAL,
            specificity REAL,
            correctness REAL,
            reasoning TEXT,
            alternatives TEXT,
            UNIQUE(ts, query)
        );

        CREATE TABLE error_patterns (
            id TEXT PRIMARY KEY,
            error_type TEXT NOT NULL,
            context TEXT,
            solution TEXT,
            success_rate REAL DEFAULT 0.0,
            occurrences INTEGER DEFAULT 1,
            last_seen TEXT DEFAULT CURRENT_TIMESTAMP,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE tool_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts INTEGER NOT NULL,
            tool TEXT NOT NULL,
            file_path TEXT,
            session_pwd TEXT,
            metadata TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE self_heal_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts INTEGER NOT NULL,
            ok INTEGER DEFAULT 0,
            warn INTEGER DEFAULT 0,
            error INTEGER DEFAULT 0,
            fixed INTEGER DEFAULT 0,
            details TEXT,
            UNIQUE(ts)
        );
        """
    )

    # Papers: 4 foundational convergence papers + 2 extra harness/agent papers
    papers = [
        (
            "2603.28052",
            "Meta-Harness: End-to-End Optimization of Model Harnesses",
            json.dumps(["Lee et al."]),
            "Outer-loop harness optimization over uncompressed trace filesystems.",
            "https://arxiv.org/abs/2603.28052",
            5,
            0,
            "[]",
            json.dumps({"category": "Agents and reliability"}),
        ),
        (
            "2608.11095",
            "Catastrophic Remembering: Why Does CLAUDE.md Keep Growing?",
            json.dumps(["Chakrabarti et al."]),
            "Provenance rationale comments prevent instruction rot and cut bloat by 99.3%.",
            "https://arxiv.org/abs/2608.11095",
            5,
            0,
            "[]",
            json.dumps({"category": "Agents and reliability"}),
        ),
        (
            "2605.06614",
            "SkillOS: Cross-Backbone Skill Operating System for Agents",
            json.dumps(["Author A"]),
            "Portable markdown skills compiled across heterogeneous model backbones.",
            "https://arxiv.org/abs/2605.06614",
            5,
            0,
            "[]",
            json.dumps({"category": "Agents and reliability"}),
        ),
        (
            "2612.02442",
            "Freehand: Minimal Shell, Memory, and Meter Harness for Frontier Models",
            json.dumps(["Author B"]),
            "Measuring cage overhead against shell, memory, and meter primitives.",
            "https://arxiv.org/abs/2612.02442",
            5,
            0,
            "[]",
            json.dumps({"category": "Agents and reliability"}),
        ),
        (
            "2602.08234",
            "SkillRL: Evolving Agent Skills via Reinforcement Learning",
            json.dumps(["Author C"]),
            "Skill curation with RL feedback loops.",
            "https://arxiv.org/abs/2602.08234",
            5,
            0,
            "[]",
            json.dumps({"category": "RL and post-training"}),
        ),
        (
            "2512.24601",
            "Recursive Language Models for Long-Horizon Context",
            json.dumps(["Author D"]),
            "Recursive context delegation over large trace archives.",
            "https://arxiv.org/abs/2512.24601",
            5,
            0,
            "[]",
            json.dumps({"category": "Architecture"}),
        ),
    ]
    cur.executemany(
        """
        INSERT INTO papers (id, title, authors, abstract, url, relevance, applied, session_ids, metadata)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        papers,
    )

    # Sessions & URLs & Findings
    cur.executemany(
        "INSERT INTO sessions (id, topic, status, project) VALUES (?, ?, ?, ?)",
        [
            ("sess-1", "wiring audit and sqlite migrations", "archived", "researchgravity"),
            ("sess-2", "neurips substrate oracle indexing", "active", "neurips"),
        ],
    )
    cur.execute(
        "INSERT INTO urls (session_id, url, tier, category, relevance) VALUES (?, ?, ?, ?, ?)",
        ("sess-1", "https://arxiv.org/abs/2603.28052", 1, "paper", 5),
    )
    cur.executemany(
        "INSERT INTO findings (id, session_id, content, type, confidence, project) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                "f-1",
                "sess-1",
                "wiring_audit detected guarded repo-local import regression in mcp_raw server",
                "technical",
                0.95,
                "researchgravity",
            ),
            (
                "f-2",
                "sess-2",
                "portable-shell-skill executed cleanly across claude and gemini backbones",
                "insight",
                0.92,
                "neurips",
            ),
            (
                "f-3",
                "sess-1",
                "antigravity sqlite busy timeout resolved database lock contention",
                "fix",
                0.9,
                "researchgravity",
            ),
        ],
    )

    # Error patterns (including an EZRA row and a secret row that MUST be filtered)
    cur.executemany(
        """
        INSERT INTO error_patterns (id, error_type, context, solution, success_rate, occurrences)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        [
            (
                "err-1",
                "sqlite_database_locked",
                "antigravity.db concurrent writer blocked during sqlite_vec ingest",
                "Use WAL mode and read-only URI for readers",
                0.9,
                640,
            ),
            (
                "err-2",
                "import_wiring_drift",
                "Guarded repo-local import silently disabled coherence_engine module",
                "Run python3 scripts/audit/wiring_audit.py --ci",
                0.85,
                180,
            ),
            (
                "err-3",
                "pytest_fixture_leak",
                "Integration test touched ~/.agent-core instead of tmp_path fixture",
                "Always pass tmp_path db_path in tests",
                0.95,
                95,
            ),
            (
                "err-ezra",
                "ezra_sso_timeout",
                "helloezra adecco ServiceNow connector auth failed",
                "Do not include employer incidents",
                0.5,
                999,
            ),
        ],
    )

    # DQ scores: multiple models, unknown model, low-DQ, golden anchors, EZRA & secret rows
    dq_rows = [
        # opus: 4 rows
        (1001, "Design a deterministic sqlite read-only audit pipeline for harness rules", 0.8, "claude-opus-4-6", 0.92),
        (1002, "Refactor wiring_audit AST visitor to prevent double counting nested try blocks", 0.75, "claude-opus-4-6", 0.89),
        (1003, "Debug why concurrent sqlite ingestion drops vector index rows under load", 0.9, "claude-opus-4-6", 0.52),
        (1004, "Trace cross-backbone skill portability degradation across tool schemas", 0.85, "claude-opus-4-6", 0.58),
        # sonnet: 3 rows
        (1005, "Implement stratified evaluation task sampler from local session logs", 0.7, "claude-sonnet-4-6", 0.88),
        (1006, "Investigate duplicate markdown instruction propagation across project repos", 0.65, "claude-sonnet-4-6", 0.49),
        (1007, "Investigate duplicate markdown instruction propagation across project repos", 0.65, "claude-sonnet-4-6", 0.51),
        # gemini: 2 rows
        (1008, "Generate Black Amethyst telemetry dashboard without external JS dependencies", 0.6, "gemini-2.5-pro", 0.91),
        (1009, "Reconcile arXiv paper metadata backfill schema with existing papers table", 0.7, "gemini-2.5-pro", 0.60),
        # Excluded: unknown model & NULL dq_score
        (1010, "Unknown model sample query that should not appear in routing matrix", 0.5, "unknown", 0.80),
        (1011, "Null score query for edge case handling verification", 0.5, "claude-sonnet-4-6", None),
        # Excluded: EZRA / Adecco / helloezra queries
        (1012, "Fix EZRA ServiceNow Power Platform SSO token refresh for Adecco tenant", 0.8, "claude-opus-4-6", 0.41),
        (1013, "Deploy helloezra coaching connector update in production workspace", 0.7, "claude-sonnet-4-6", 0.93),
        # Excluded/scrubbed: secret tokens in query
        (1014, "Debug openai call failing with key sk-proj-1234567890abcdef1234567890", 0.7, "claude-sonnet-4-6", 0.45),
        (1015, "Check HTTP header Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secretpayload", 0.7, "claude-sonnet-4-6", 0.42),
        (1016, "Verify config parser when api_key=super_secret_token_999 is passed", 0.7, "claude-sonnet-4-6", 0.44),
    ]
    cur.executemany(
        "INSERT INTO dq_scores (ts, query, complexity, model, dq_score) VALUES (?, ?, ?, ?, ?)",
        dq_rows,
    )

    # Session outcomes: abandoned, partial, struggled, success, EZRA, secret
    cur.executemany(
        """
        INSERT INTO session_outcomes (id, session_id, intent, outcome, quality, models_used, date)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        [
            ("so-1", "sess-1", "Migrate legacy MCP server tools to unified schema without downtime", "abandoned", 2.0, '["claude-opus-4-6"]', "2026-12-01"),
            ("so-2", "sess-1", "Stabilize flaky async extension capture tests under parallel pytest", "struggled", 2.5, '["claude-sonnet-4-6"]', "2026-12-02"),
            ("so-3", "sess-2", "Build automated FTS5 index rebuild script for conference workshop data", "partial", 3.0, '["gemini-2.5-pro"]', "2026-12-03"),
            ("so-4", "sess-2", "Verify clean wiring audit before tagging release", "success", 5.0, '["claude-opus-4-6"]', "2026-12-04"),
            ("so-ezra", "sess-ezra", "Update EZRA Adecco SharePoint connector permissions", "abandoned", 1.5, '["claude-opus-4-6"]', "2026-12-05"),
            ("so-sec", "sess-sec", "Rotate service account with Bearer supersecretjwt12345", "partial", 2.0, '["claude-sonnet-4-6"]', "2026-12-06"),
        ],
    )

    # Tool events: shell primitives + non-shell tool + skill usage hit
    tool_events = [
        (2001, "Bash", "/Users/dicoangelo/projects/apps/researchgravity/scripts/audit/wiring_audit.py", "/tmp", json.dumps({"cmd": "pytest"})),
        (2002, "Read", "/Users/dicoangelo/.agents/skills/portable-shell-skill/SKILL.md", "/tmp", json.dumps({"skill": "portable-shell-skill"})),
        (2003, "Edit", "/Users/dicoangelo/projects/apps/researchgravity/storage/engine.py", "/tmp", json.dumps({})),
        (2004, "Write", "/Users/dicoangelo/projects/apps/researchgravity/tests/test_sample.py", "/tmp", json.dumps({})),
        (2005, "Grep", "/Users/dicoangelo/projects/apps/researchgravity", "/tmp", json.dumps({"pattern": "wiring_audit"})),
        (2006, "Glob", "/Users/dicoangelo/projects/apps/researchgravity", "/tmp", json.dumps({})),
        (2007, "WebFetch", "https://arxiv.org/abs/2603.28052", "/tmp", json.dumps({})),
    ]
    cur.executemany(
        "INSERT INTO tool_events (ts, tool, file_path, session_pwd, metadata) VALUES (?, ?, ?, ?, ?)",
        tool_events,
    )

    # Self heal outcomes: 3 checks, total fixed = 5
    cur.executemany(
        "INSERT INTO self_heal_outcomes (ts, ok, warn, error, fixed, details) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (3001, 10, 1, 0, 2, "{}"),
            (3002, 12, 0, 1, 3, "{}"),
            (3003, 15, 0, 0, 0, "{}"),
        ],
    )

    conn.commit()
    conn.close()
    return db_path


def _create_synthetic_instructions(base_dir: Path) -> dict[str, Path]:
    """Create synthetic CLAUDE.md/AGENTS.md workspace including EZRA & ignored dirs."""
    root_claude = base_dir / "CLAUDE.md"
    proj_a = base_dir / "alpha_app"
    proj_b = base_dir / "beta_app"
    ezra_dir = base_dir / "ezra-portal"
    adecco_dir = base_dir / "adecco_sync"
    git_dir = base_dir / ".git"
    node_dir = base_dir / "node_modules" / "pkg"

    for d in (proj_a, proj_b, ezra_dir, adecco_dir, git_dir, node_dir):
        d.mkdir(parents=True, exist_ok=True)

    bloat_text = (
        "ALWAYS format every single intermediate reasoning step inside deeply nested "
        "ceremonial markdown tables containing verbose redundant executive summaries, "
        "repeated timestamp headers, multi-paragraph disclaimers, architectural recaps, "
        "and superfluous narrative boilerplate across every routine single-line utility "
        "script edit regardless of task scope or user brevity preference so that context "
        "windows saturate rapidly before actual engineering begins."
    )

    root_claude.write_text(
        "\n".join(
            [
                "# Sovereign Harness Rules",
                "",
                "## Safety & Verification",
                "<!-- why: arXiv:2608.11095 incident 2026-07-30 silent import drift -->",
                "- ALWAYS run wiring_audit.py before merging changes to mcp_raw or storage modules.",
                "- NEVER write directly to antigravity.db in read-only audit tools because sqlite_database_locked errors corrupt concurrent sessions.",
                "- ALWAYS verify pytest fixtures use tmp_path instead of mutating home directories.",
                "",
                "## Verbose Legacy Rules",
                f"- {bloat_text}",
                "- Use pastel purple drop shadows on deprecated legacy splash modals.",
                "",
                "```bash",
                "# Code block content should not be parsed as markdown rules",
                "- NEVER treat fenced code block comments as CLAUDE.md rules",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )

    proj_a_agents = proj_a / "AGENTS.md"
    proj_a_agents.write_text(
        "\n".join(
            [
                "# Alpha App Agent Rules",
                "",
                "## Shared Guardrails",
                "- ALWAYS verify pytest fixtures use tmp_path instead of mutating home directories.",
                "- ALWAYS use Bash and Read tools carefully when inspecting antigravity sqlite tables.",
                "- Prefer single-file static HTML output with zero external CDN dependencies (since 2026-09-01 offline reliability fix).",
                "",
            ]
        ),
        encoding="utf-8",
    )

    proj_b_claude = proj_b / "CLAUDE.md"
    proj_b_claude.write_text(
        "\n".join(
            [
                "# Beta App Rules",
                "",
                "## Duplicated & Orphan Rules",
                "- ALWAYS verify pytest fixtures use tmp_path instead of mutating home directories.",
                "- Keep legacy fax printer driver documentation synchronized weekly.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # Employer EZRA / Adecco files (MUST be strictly excluded!)
    ezra_claude = ezra_dir / "CLAUDE.md"
    ezra_claude.write_text(
        "# EZRA Employer Rules\n- NEVER leak helloezra ServiceNow credentials.\n",
        encoding="utf-8",
    )
    adecco_agents = adecco_dir / "AGENTS.md"
    adecco_agents.write_text(
        "# Adecco Work Rules\n- Always route through Adecco enterprise tenant.\n",
        encoding="utf-8",
    )

    # Ignored directory files (MUST be excluded)
    (git_dir / "CLAUDE.md").write_text("# Git internal\n- NEVER touch git objects.\n", encoding="utf-8")
    (node_dir / "AGENTS.md").write_text("# Node pkg\n- NEVER edit vendor files.\n", encoding="utf-8")

    return {
        "root": base_dir,
        "root_claude": root_claude,
        "proj_a_agents": proj_a_agents,
        "proj_b_claude": proj_b_claude,
        "ezra_claude": ezra_claude,
        "adecco_agents": adecco_agents,
    }


def _create_synthetic_skills(skills_root: Path) -> Path:
    """Create portable, vendor-locked, overlapping, stub/prune, and EZRA skills."""
    skills_dir = skills_root / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean portable skill (actively used in synthetic tool_events + findings -> KEEP)
    portable = skills_dir / "portable-shell-skill"
    portable.mkdir()
    (portable / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: portable-shell-skill",
                "description: Cross-backbone shell inspection and SQLite diagnostics using standard CLI tools.",
                "---",
                "",
                "# Portable Shell Skill",
                "",
                "Use standard POSIX shell commands (`python3`, `sqlite3`, `rg`) and standard MCP tools.",
                "Works identically across Claude, Gemini, Codex, and local open-weight runners.",
                "Always pass explicit file paths and emit structured JSON output for downstream piping.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # 2. Vendor-locked skill (Claude + Antigravity lock-in signals -> PORTABILIZE)
    locked = skills_dir / "claude-locked-workflow"
    locked.mkdir()
    (locked / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: claude-locked-workflow",
                "description: Workflow tightly coupled to proprietary harness internals.",
                "---",
                "",
                "# Claude Locked Workflow",
                "",
                "1. Read `~/.claude/settings.json` and edit `CLAUDE.md` directly.",
                "2. Call `mcp__claude` and `claude-in-chrome` to drive the browser.",
                "3. Track steps via `TodoWrite` and finish with `ExitPlanMode`.",
                "4. Delegate via `invoke_subagent`, report via `update_steps`, and prompt with `ask_question`.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # 3. Three overlapping unused skills (shared prefix & description/headings -> MERGE)
    overlap_body = "\n".join(
        [
            "## Web Extraction Pipeline",
            "Scrape web pages and crawl documentation endpoints into clean local markdown output.",
            "## Pagination and Filtering",
            "Filter target routes, normalize markdown headings, and persist scraped artifacts locally.",
        ]
    )
    for idx in (1, 2, 3):
        ov_dir = skills_dir / f"firecrawl-clone-{idx}"
        ov_dir.mkdir()
        (ov_dir / "SKILL.md").write_text(
            "\n".join(
                [
                    "---",
                    f"name: firecrawl-clone-{idx}",
                    "description: Scrape web pages and crawl documentation endpoints into clean markdown files.",
                    "---",
                    "",
                    overlap_body,
                    "",
                ]
            ),
            encoding="utf-8",
        )

    # 4. Tiny stub skill (tokens < 30 -> PRUNE)
    stub = skills_dir / "empty-stub-skill"
    stub.mkdir()
    (stub / "SKILL.md").write_text("# Stub\nTODO.\n", encoding="utf-8")

    # 5. Huge bloat skill without frontmatter and 0 usage (tokens > 2500 -> PRUNE)
    bloat = skills_dir / "unstructured-mega-bloat"
    bloat.mkdir()
    bloat_paragraph = (
        "This unstructured skill repeats verbose legacy documentation without any YAML "
        "frontmatter header or clear cross-backbone invocation contract. "
    )
    (bloat / "SKILL.md").write_text("# Bloated Skill\n\n" + (bloat_paragraph * 90), encoding="utf-8")

    # 6. EZRA skill (MUST be excluded!)
    ezra_skill = skills_dir / "ezra-it-operations"
    ezra_skill.mkdir()
    (ezra_skill / "SKILL.md").write_text(
        "---\nname: ezra-it-operations\ndescription: EZRA Adecco ServiceNow operations.\n---\n# EZRA\n",
        encoding="utf-8",
    )

    return skills_dir


@pytest.fixture
def synthetic_env(tmp_path: Path) -> dict[str, Any]:
    """Provide a complete isolated test environment for all compiler pillars."""
    db_path = _create_synthetic_antigravity_db(tmp_path / "antigravity.db")
    compiler_db = tmp_path / "harness_compiler.db"
    out_home = tmp_path / "harness-compiler"
    inst_info = _create_synthetic_instructions(tmp_path / "workspace")
    skills_dir = _create_synthetic_skills(tmp_path / "agent_skills")
    return {
        "tmp_path": tmp_path,
        "db_path": db_path,
        "compiler_db": compiler_db,
        "out_home": out_home,
        "instructions": inst_info,
        "skills_dir": skills_dir,
    }


# ---------------------------------------------------------------------------
# 1. Core Contracts, Tier-1 EZRA Isolation, Store Read-Only & Persistence
# ---------------------------------------------------------------------------


class TestCoreAndIsolation:
    def test_is_ezra_path_blocks_employer_terms_case_insensitively(self) -> None:
        assert is_ezra_path("/Users/dicoangelo/projects/ezra-portal/CLAUDE.md") is True
        assert is_ezra_path("/Users/dicoangelo/.agents/skills/EZRA-it-operations/SKILL.md") is True
        assert is_ezra_path("Connect to HelloEzra SSO endpoint") is True
        assert is_ezra_path("Adecco enterprise ServiceNow ticket") is True
        assert is_ezra_path("/Users/dicoangelo/projects/apps/researchgravity/CLAUDE.md") is False
        assert is_ezra_path("Metaventions Black Amethyst harness compiler") is False

    def test_estimate_tokens_and_to_dict(self) -> None:
        assert estimate_tokens("") == 0
        assert estimate_tokens("hi") == 1
        assert estimate_tokens("a" * 400) == 100
        rule = RuleRecord(
            rule_id="r1",
            file_path="/tmp/CLAUDE.md",
            line_no=5,
            section="Safety",
            text="NEVER leak credentials.",
            tokens=6,
            has_provenance=True,
            provenance_refs=["why: incident"],
            telemetry_hits=2,
            status="ACTIVE_GROUNDED",
        )
        as_dict = to_dict(rule)
        assert as_dict["rule_id"] == "r1"
        assert as_dict["status"] == "ACTIVE_GROUNDED"

    def test_open_antigravity_ro_is_strictly_read_only(self, synthetic_env: dict[str, Any]) -> None:
        conn = open_antigravity_ro(synthetic_env["db_path"])
        try:
            count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            assert count == 6
            with pytest.raises(sqlite3.OperationalError):
                conn.execute(
                    "INSERT INTO papers (id, title) VALUES ('readonly-test', 'Must Fail')"
                )
        finally:
            conn.close()

    def test_zero_em_dashes_across_compiler_source_files(self) -> None:
        pkg_dir = REPO_ROOT / "harness_compiler"
        py_files = sorted(pkg_dir.glob("*.py"))
        assert len(py_files) >= 8
        for py_file in py_files:
            content = py_file.read_text(encoding="utf-8")
            assert EM_DASH not in content, f"Em dash found in source file: {py_file}"

    def test_compiler_store_records_and_lists_runs(self, synthetic_env: dict[str, Any]) -> None:
        store = CompilerStore(synthetic_env["compiler_db"])
        store.init_schema()

        rot = RotAuditReport(
            scanned_files=1,
            total_rules=2,
            total_tokens=100,
            provenance_coverage_pct=50.0,
            estimated_prunable_tokens=20,
            prunable_pct=20.0,
            duplicate_rules=0,
            overall_risk_score=18.5,
            files=[],
            generated_at="2026-12-16T00:00:00Z",
        )
        meter = FreehandMeter(
            shell_tool_calls=6,
            memory_items=11,
            instruction_tokens=100,
            instruction_overhead_ratio=0.0008,
            auto_fix_count=5,
            self_heal_checks=3,
            recommended_cage_reduction_pct=0.0,
        )
        suite = PersonalEvalSuite(
            suite_path="/tmp/eval.jsonl",
            task_count=0,
            by_category={},
            model_matrix=[],
            freehand_meter=meter,
            tasks=[],
            generated_at="2026-12-16T00:00:00Z",
        )
        skills = SkillCurationReport(
            total_skills=0,
            total_tokens=0,
            avg_portability=100.0,
            action_counts={},
            skills=[],
            generated_at="2026-12-16T00:00:00Z",
        )
        receipt = CompileRunReceipt(
            run_id="run-test-001",
            run_dir="/tmp/run-test-001",
            passed_verify_before_commit=True,
            gate_checks=[{"gate": "zero_ezra_leak", "passed": True}],
            rot_report=rot,
            eval_suite=suite,
            skill_report=skills,
            paper_proposals=[],
            created_at="2026-12-16T00:00:00Z",
        )

        store.record_run(receipt)
        store.record_rule_snapshot(receipt.run_id, rot)
        runs = store.list_runs(limit=5)
        assert len(runs) == 1
        assert runs[0]["run_id"] == "run-test-001"


# ---------------------------------------------------------------------------
# 2. Pillar A: Catastrophic Remembering Anti-Rot Auditor (arXiv:2608.11095)
# ---------------------------------------------------------------------------


class TestRotAuditor:
    def test_discover_excludes_employer_and_ignored_dirs(self, synthetic_env: dict[str, Any]) -> None:
        inst = synthetic_env["instructions"]
        discovered = discover_instruction_files([inst["root"]])
        discovered_strs = [str(p) for p in discovered]

        assert inst["root_claude"] in discovered
        assert inst["proj_a_agents"] in discovered
        assert inst["proj_b_claude"] in discovered
        for p_str in discovered_strs:
            assert not is_ezra_path(p_str), f"EZRA path leaked into discovery: {p_str}"
            assert ".git" not in Path(p_str).parts
            assert "node_modules" not in Path(p_str).parts

    def test_parse_rules_detects_provenance_sections_and_skips_code_fences(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        root_claude = synthetic_env["instructions"]["root_claude"]
        rules = parse_rules(root_claude)
        texts = [r.text for r in rules]

        # Code-fence content must NOT be parsed as a rule
        assert not any("fenced code block" in t for t in texts)

        # Provenance via adjacent <!-- why: ... --> HTML comment
        wiring_rule = next(r for r in rules if "wiring_audit.py" in r.text)
        assert wiring_rule.has_provenance is True
        assert wiring_rule.provenance_refs
        assert "Safety" in wiring_rule.section

        # Provenance via inline "because"
        sqlite_rule = next(r for r in rules if "antigravity.db" in r.text)
        assert sqlite_rule.has_provenance is True

        # Unprovenanced rule receives suggested_comment
        orphan_rule = next(r for r in rules if "pastel purple" in r.text)
        assert orphan_rule.has_provenance is False
        assert "<!-- why:" in orphan_rule.suggested_comment

    def test_cross_reference_telemetry_matches_db_and_handles_missing_db(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        rules = parse_rules(synthetic_env["instructions"]["root_claude"])
        cross_reference_telemetry(rules, db_path=synthetic_env["db_path"])

        wiring_rule = next(r for r in rules if "wiring_audit.py" in r.text)
        sqlite_rule = next(r for r in rules if "antigravity.db" in r.text)
        orphan_rule = next(r for r in rules if "pastel purple" in r.text)

        assert wiring_rule.telemetry_hits > 0
        assert sqlite_rule.telemetry_hits > 0
        assert orphan_rule.telemetry_hits == 0

        # Missing DB must degrade gracefully without crashing
        fresh_rules = parse_rules(synthetic_env["instructions"]["root_claude"])
        cross_reference_telemetry(fresh_rules, db_path=synthetic_env["tmp_path"] / "nonexistent.db")
        assert all(r.telemetry_hits == 0 for r in fresh_rules)

    def test_run_rot_audit_duplicates_classification_risk_and_non_destructive_diff(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        inst = synthetic_env["instructions"]
        originals = {
            p: p.read_text(encoding="utf-8")
            for p in (inst["root_claude"], inst["proj_a_agents"], inst["proj_b_claude"])
        }

        out_dir = synthetic_env["tmp_path"] / "rot_out"
        report = run_rot_audit(
            paths=[inst["root"], inst["ezra_claude"]],
            db_path=synthetic_env["db_path"],
            out_dir=out_dir,
        )

        # Tier-1 EZRA isolation even when ezra file is explicitly passed
        assert report.scanned_files == 3
        for fsum in report.files:
            assert not is_ezra_path(fsum.file_path)

        # Duplicates detected across root_claude, proj_a_agents, proj_b_claude
        assert report.duplicate_rules >= 2
        all_rules = [r for f in report.files for r in f.rules]
        statuses = {r.status for r in all_rules}
        assert "ACTIVE_GROUNDED" in statuses
        assert "DUPLICATE" in statuses
        assert any(r.duplicate_of is not None for r in all_rules if r.status == "DUPLICATE")
        assert any(r.status in ("BLOAT_CANDIDATE", "STALE_ORPHAN") for r in all_rules)

        # Risk scores bounded 0-100
        assert 0.0 <= report.overall_risk_score <= 100.0
        for fsum in report.files:
            assert 0.0 <= fsum.catastrophic_risk_score <= 100.0

        # Candidate diff exists, has zero em dashes, zero EZRA leaks
        assert report.candidate_diff_path is not None
        diff_path = Path(report.candidate_diff_path)
        assert diff_path.exists()
        diff_text = diff_path.read_text(encoding="utf-8")
        assert EM_DASH not in diff_text
        assert not is_ezra_path(diff_text)

        # Standalone write_candidate_diff also works cleanly
        diff_path_2 = write_candidate_diff(report, synthetic_env["tmp_path"] / "rot_out_2")
        assert diff_path_2.exists()
        assert EM_DASH not in diff_path_2.read_text(encoding="utf-8")

        # Strict non-destructive guarantee: live instruction files byte-identical
        for p, expected in originals.items():
            assert p.read_text(encoding="utf-8") == expected


# ---------------------------------------------------------------------------
# 3. Pillar B: Personal Trajectory Eval Suite & Freehand Meter (arXiv:2612.02442)
# ---------------------------------------------------------------------------


class TestPersonalEvalAndFreehandMeter:
    def test_model_routing_matrix_aggregates_and_excludes_unknown(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        conn = open_antigravity_ro(synthetic_env["db_path"])
        try:
            matrix = build_model_routing_matrix(conn)
        finally:
            conn.close()

        models = [m.model for m in matrix]
        assert "unknown" not in models
        assert "claude-opus-4-6" in models
        assert "claude-sonnet-4-6" in models
        assert "gemini-2.5-pro" in models
        # Ordered by samples descending
        samples = [m.samples for m in matrix]
        assert samples == sorted(samples, reverse=True)
        for m in matrix:
            assert 0.0 <= m.min_dq <= m.avg_dq <= m.max_dq <= 1.0

    def test_extract_tasks_stratified_ezra_isolated_and_secret_scrubbed(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        conn = open_antigravity_ro(synthetic_env["db_path"])
        try:
            tasks = extract_personal_eval_tasks(conn, max_tasks=60)
        finally:
            conn.close()

        categories = {t.category for t in tasks}
        assert "error_recovery" in categories
        assert "low_dq_reasoning" in categories
        assert "session_completion" in categories
        assert "golden_anchor" in categories

        # Check error difficulty threshold (occurrences >= 500 -> hard)
        lock_task = next(t for t in tasks if "sqlite_database_locked" in (t.prompt_summary + t.failure_signal))
        assert lock_task.difficulty == "hard"

        # Zero EZRA leakage and zero raw secret tokens
        for t in tasks:
            blob = json.dumps(to_dict(t))
            assert not is_ezra_path(blob), f"EZRA leaked into eval task: {blob}"
            assert "sk-proj-" not in blob
            assert "eyJhbGciOiJIUzI1NiJ9" not in blob
            assert "super_secret_token_999" not in blob
            assert "supersecretjwt12345" not in blob

    def test_compute_freehand_meter_and_cage_reduction(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        conn = open_antigravity_ro(synthetic_env["db_path"])
        try:
            lean_meter = compute_freehand_meter(conn, instruction_tokens=2000)
            bloated_meter = compute_freehand_meter(conn, instruction_tokens=12000)
            extreme_meter = compute_freehand_meter(conn, instruction_tokens=500000)
        finally:
            conn.close()

        # 6 shell tool calls (Bash, Read, Edit, Write, Grep, Glob; excludes WebFetch)
        assert lean_meter.shell_tool_calls == 6
        # memory_items = 6 papers + 3 findings + 2 sessions = 11
        assert lean_meter.memory_items == 11
        assert lean_meter.auto_fix_count == 5
        assert lean_meter.self_heal_checks == 3
        assert lean_meter.instruction_overhead_ratio == round(2000 / 128000.0, 4)
        assert lean_meter.recommended_cage_reduction_pct == 0.0

        assert bloated_meter.instruction_overhead_ratio == round(12000 / 128000.0, 4)
        assert 0.0 < bloated_meter.recommended_cage_reduction_pct <= 95.0
        assert extreme_meter.recommended_cage_reduction_pct == 95.0

    def test_build_personal_eval_suite_jsonl_and_missing_db(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        out_jsonl = synthetic_env["tmp_path"] / "eval_suite.jsonl"
        suite = build_personal_eval_suite(
            db_path=synthetic_env["db_path"],
            out_path=out_jsonl,
            instruction_tokens=4500,
            max_tasks=60,
        )

        assert out_jsonl.exists()
        assert suite.task_count == len(suite.tasks)
        assert suite.task_count >= 8

        lines = [line for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == suite.task_count
        parsed = [json.loads(line) for line in lines]
        task_ids = [row["task_id"] for row in parsed]
        assert task_ids == sorted(task_ids)

        raw_jsonl = out_jsonl.read_text(encoding="utf-8")
        assert not is_ezra_path(raw_jsonl)
        assert "sk-proj-" not in raw_jsonl
        assert EM_DASH not in raw_jsonl

        # Direct write_eval_suite_jsonl check
        out_jsonl_2 = write_eval_suite_jsonl(suite.tasks, synthetic_env["tmp_path"] / "eval_suite_2.jsonl")
        assert out_jsonl_2.exists()

        # Missing DB degrades gracefully
        empty_suite = build_personal_eval_suite(
            db_path=synthetic_env["tmp_path"] / "missing.db",
            out_path=synthetic_env["tmp_path"] / "empty.jsonl",
            instruction_tokens=0,
        )
        assert empty_suite.task_count == 0


# ---------------------------------------------------------------------------
# 4. Pillar C: SkillOS Cross-Backbone Skill Curator (arXiv:2605.06614)
# ---------------------------------------------------------------------------


class TestSkillCurator:
    def test_discover_skill_files_excludes_ezra(self, synthetic_env: dict[str, Any]) -> None:
        found = discover_skill_files([synthetic_env["skills_dir"]])
        names = [p.parent.name for p in found]
        assert "portable-shell-skill" in names
        assert "claude-locked-workflow" in names
        assert not any(is_ezra_path(str(p)) for p in found)

    def test_audit_skill_file_portability_and_vendor_lock(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        portable_path = synthetic_env["skills_dir"] / "portable-shell-skill" / "SKILL.md"
        locked_path = synthetic_env["skills_dir"] / "claude-locked-workflow" / "SKILL.md"

        portable_entry = audit_skill_file(
            portable_path, telemetry_blob="ran portable-shell-skill twice portable-shell-skill"
        )
        locked_entry = audit_skill_file(locked_path, telemetry_blob="")

        assert portable_entry.name == "portable-shell-skill"
        assert portable_entry.has_frontmatter is True
        assert portable_entry.portable_score >= 85.0
        assert portable_entry.usage_hits >= 1
        assert len(portable_entry.vendor_lock_signals) == 0

        assert locked_entry.name == "claude-locked-workflow"
        assert locked_entry.has_frontmatter is True
        assert locked_entry.portable_score < 75.0
        assert len(locked_entry.vendor_lock_signals) >= 3

    def test_run_skill_curation_overlap_and_actions(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        report = run_skill_curation(
            skill_dirs=[synthetic_env["skills_dir"]],
            db_path=synthetic_env["db_path"],
        )

        # 7 non-EZRA skills total (ezra-it-operations excluded)
        assert report.total_skills == 7
        by_name = {s.name: s for s in report.skills}
        assert "ezra-it-operations" not in by_name

        assert by_name["portable-shell-skill"].action == "KEEP"
        assert by_name["portable-shell-skill"].usage_hits >= 1
        assert by_name["claude-locked-workflow"].action == "PORTABILIZE"
        assert by_name["empty-stub-skill"].action == "PRUNE"
        assert by_name["unstructured-mega-bloat"].action == "PRUNE"

        # Overlapping firecrawl-clone cluster detected and classified MERGE
        for idx in (1, 2, 3):
            entry = by_name[f"firecrawl-clone-{idx}"]
            assert len(entry.overlap_with) >= 2
            assert entry.action == "MERGE"

        assert sum(report.action_counts.values()) == report.total_skills
        assert 0.0 <= report.avg_portability <= 100.0


# ---------------------------------------------------------------------------
# 5. Top 100 Backfill: Dry-Run & INSERT OR IGNORE Idempotency
# ---------------------------------------------------------------------------


class TestBackfillTop100:
    def test_backfill_dry_run_and_insert_or_ignore_idempotency(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        db_path = synthetic_env["db_path"]

        # Create a custom audit JSON with:
        # - 1 already-captured paper (should not be considered missed)
        # - 1 missed paper whose ID ALREADY exists in `papers` (must NOT overwrite!)
        # - 2 genuinely new missed papers (1 harness/agent -> rel=5, 1 general -> rel=4)
        audit_rows = [
            {
                "num": 1,
                "category": "Agents and reliability",
                "id": "2603.28052",
                "title": "OVERWRITE ATTEMPT TITLE",
                "url": "https://www.alphaxiv.org/abs/2603.28052",
                "neurips_2026": False,
                "captured_anywhere_rg": False,
            },
            {
                "num": 2,
                "category": "Agents and reliability",
                "id": "2699.00001",
                "title": "Harness Engineering with Self-Evolving Agent Eval Loops",
                "url": "https://www.alphaxiv.org/abs/2699.00001",
                "neurips_2026": True,
                "captured_anywhere_rg": False,
            },
            {
                "num": 3,
                "category": "Vision & Audio",
                "id": "2699.00002",
                "title": "Fast Image Denoising with Sparse Convolutions",
                "url": "https://www.alphaxiv.org/abs/2699.00002",
                "neurips_2026": False,
                "captured_anywhere_rg": False,
            },
            {
                "num": 4,
                "category": "Agents and reliability",
                "id": "2699.00003",
                "title": "Already Captured Paper",
                "url": "https://www.alphaxiv.org/abs/2699.00003",
                "neurips_2026": False,
                "captured_anywhere_rg": True,
            },
            {
                "num": 5,
                "category": "Evaluation",
                "id": None,
                "title": "ARC-AGI-3 Launch",
                "url": "https://arcprize.org/blog/arc-agi-3-launch",
                "neurips_2026": False,
                "captured_anywhere_rg": False,
            },
        ]
        audit_json = synthetic_env["tmp_path"] / "audit.json"
        audit_json.write_text(json.dumps(audit_rows), encoding="utf-8")

        # Step 1: dry_run=True writes nothing
        dry_res = backfill_top100(
            audit_json=audit_json, db_path=db_path, dry_run=True, fetch_arxiv=False
        )
        assert dry_res["dry_run"] is True
        assert dry_res["total_missed"] == 4
        assert dry_res["inserted"] == 0

        conn = open_antigravity_ro(db_path)
        try:
            assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 6
        finally:
            conn.close()

        # Step 2: real run inserts only the 3 new rows; existing 2603.28052 untouched
        res1 = backfill_top100(
            audit_json=audit_json, db_path=db_path, dry_run=False, fetch_arxiv=False
        )
        assert res1["dry_run"] is False
        assert res1["total_missed"] == 4
        assert res1["inserted"] == 3
        assert res1["skipped_existing"] == 1

        conn = open_antigravity_ro(db_path)
        try:
            assert conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == 9
            # Verify existing row was NOT overwritten
            existing = conn.execute(
                "SELECT title, abstract FROM papers WHERE id = '2603.28052'"
            ).fetchone()
            assert existing[0] == "Meta-Harness: End-to-End Optimization of Model Harnesses"
            assert "OVERWRITE" not in existing[0]

            # Verify relevance assignment & metadata JSON
            p1 = conn.execute(
                "SELECT relevance, applied, session_ids, metadata FROM papers WHERE id = '2699.00001'"
            ).fetchone()
            assert p1[0] == 5
            assert p1[1] == 0
            assert p1[2] == "[]"
            meta1 = json.loads(p1[3])
            assert meta1["source"] == "alphaxiv_top100_2026"
            assert meta1["neurips_2026"] is True

            p2 = conn.execute(
                "SELECT relevance FROM papers WHERE id = '2699.00002'"
            ).fetchone()
            assert p2[0] == 4

            # Verify null-id row received deterministic slug ID
            p_null = conn.execute(
                "SELECT id, relevance FROM papers WHERE id = 'arc-agi-3-launch'"
            ).fetchone()
            assert p_null is not None
            assert p_null[1] == 5
        finally:
            conn.close()

        # Step 3: second run is completely idempotent
        res2 = backfill_top100(
            audit_json=audit_json, db_path=db_path, dry_run=False, fetch_arxiv=False
        )
        assert res2["inserted"] == 0
        assert res2["skipped_existing"] == 4


# ---------------------------------------------------------------------------
# 6. Pillar D: Meta-Harness Outer Loop, Verify-Before-Commit, Dashboard & CLI
# ---------------------------------------------------------------------------


class TestMetaLoopAndDashboard:
    def test_generate_paper_bridge_proposals_prioritizes_foundational_papers(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        proposals = generate_paper_bridge_proposals(
            db_path=synthetic_env["db_path"], limit=12
        )
        assert len(proposals) >= 4
        ids = [p.paper_id for p in proposals]
        for core_id in ("2603.28052", "2608.11095", "2605.06614", "2612.02442"):
            assert core_id in ids
        valid_pillars = {
            "FREEHAND_RUNTIME",
            "ANTI_ROT_PROVENANCE",
            "SKILLOS_CURATION",
            "META_HARNESS_LOOP",
        }
        for prop in proposals:
            assert prop.target_pillar in valid_pillars
            assert EM_DASH not in prop.hypothesis
            assert EM_DASH not in prop.mutation_diff_outline

    def test_verify_before_commit_gates_catch_ezra_leak(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        inst = synthetic_env["instructions"]
        rot = run_rot_audit(
            paths=[inst["root"]],
            db_path=synthetic_env["db_path"],
            out_dir=synthetic_env["out_home"] / "gate_test",
        )
        suite = build_personal_eval_suite(
            db_path=synthetic_env["db_path"],
            out_path=synthetic_env["out_home"] / "gate_test" / "eval.jsonl",
            instruction_tokens=rot.total_tokens,
        )
        skills = run_skill_curation(
            skill_dirs=[synthetic_env["skills_dir"]],
            db_path=synthetic_env["db_path"],
        )

        passed, checks = evaluate_verify_before_commit_gates(rot, suite, skills)
        assert passed is True
        gate_names = {c.get("name") or c.get("gate") for c in checks}
        assert "zero_ezra_leak" in gate_names
        assert "non_destructive_candidates" in gate_names
        assert "eval_suite_non_empty" in gate_names
        assert "zero_dropped_grounded_rules" in gate_names

        # Inject a simulated EZRA leak into eval tasks -> gate MUST fail!
        leaked_task = EvalTask(
            task_id="leak-1",
            source="test",
            category="error_recovery",
            prompt_summary="Leaked EZRA Adecco workflow",
            difficulty="hard",
            historical_model="claude-opus-4-6",
            historical_dq=0.5,
            failure_signal="ezra",
            created_at="2026-12-16T00:00:00Z",
        )
        suite.tasks.append(leaked_task)
        passed_after, checks_after = evaluate_verify_before_commit_gates(rot, suite, skills)
        assert passed_after is False
        ezra_check = next(
            c for c in checks_after if (c.get("name") or c.get("gate")) == "zero_ezra_leak"
        )
        assert ezra_check["passed"] is False

    def test_compile_harness_end_to_end_and_zero_em_dashes(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        inst = synthetic_env["instructions"]
        originals = {
            p: p.read_text(encoding="utf-8")
            for p in (inst["root_claude"], inst["proj_a_agents"], inst["proj_b_claude"])
        }

        receipt = compile_harness(
            paths=[inst["root"]],
            skill_dirs=[synthetic_env["skills_dir"]],
            db_path=synthetic_env["db_path"],
            compiler_db=synthetic_env["compiler_db"],
            out_home=synthetic_env["out_home"],
        )

        assert receipt.passed_verify_before_commit is True
        run_dir = Path(receipt.run_dir)
        assert run_dir.exists()
        assert (run_dir / "receipt.json").exists()
        assert (run_dir / "pruned_candidates.md").exists()
        assert (run_dir / "report.md").exists()
        assert (run_dir / "report.html").exists()
        assert (synthetic_env["out_home"] / "latest_report.html").exists()
        assert (synthetic_env["out_home"] / "latest_receipt.json").exists()

        # Verify CompilerStore persisted the run
        store = CompilerStore(synthetic_env["compiler_db"])
        runs = store.list_runs(limit=10)
        assert any(r["run_id"] == receipt.run_id for r in runs)

        # Verify Markdown & HTML reports: zero em dashes, zero employer data leaks, Black Amethyst palette
        md_text = Path(receipt.report_md_path).read_text(encoding="utf-8")
        html_text = Path(receipt.report_html_path).read_text(encoding="utf-8")
        receipt_json_text = (run_dir / "receipt.json").read_text(encoding="utf-8")
        candidates_text = (run_dir / "pruned_candidates.md").read_text(encoding="utf-8")
        eval_jsonl_text = Path(receipt.eval_suite.suite_path).read_text(encoding="utf-8")

        for label, content in (
            ("report.md", md_text),
            ("report.html", html_text),
            ("receipt.json", receipt_json_text),
            ("pruned_candidates.md", candidates_text),
            ("personal_eval_suite.jsonl", eval_jsonl_text),
        ):
            assert EM_DASH not in content, f"Em dash found in {label}"
            lowered = content.lower()
            for leaked_marker in (
                "ezra-portal",
                "adecco_sync",
                "helloezra",
                "servicenow",
                "ezra-it-operations",
                "sharepoint",
                "coaching connector",
            ):
                assert leaked_marker not in lowered, (
                    f"Employer data marker {leaked_marker!r} leaked into {label}"
                )

        # Every data section (excluding the zero_ezra_leak gate name/description) must pass is_ezra_path == False
        receipt_dict = to_dict(receipt)
        for section_key in ("rot_report", "eval_suite", "skill_report", "paper_proposals"):
            section_blob = json.dumps(receipt_dict[section_key])
            assert not is_ezra_path(section_blob), f"EZRA token leaked into {section_key}"
        assert not is_ezra_path(candidates_text)
        assert not is_ezra_path(eval_jsonl_text)

        # Direct renderer functions also emit zero em dashes
        assert EM_DASH not in render_markdown_report(receipt)
        direct_html = render_html_dashboard(receipt)
        assert EM_DASH not in direct_html

        # Black Amethyst brand palette check
        html_lower = html_text.lower()
        assert "#050508" in html_lower
        assert "#10111b" in html_lower
        assert "#a855f7" in html_lower
        assert "#38bdf8" in html_lower

        # Live instruction files remained completely untouched
        for p, expected in originals.items():
            assert p.read_text(encoding="utf-8") == expected


# ---------------------------------------------------------------------------
# 7. Phase 2: Shadow-Replay A/B Runner, Scorecard Rendering & Negative Gates
# ---------------------------------------------------------------------------


class TestShadowReplayPhase2:
    def test_build_candidate_rules_preserves_grounded_prunes_dupes_and_tightens_bloat(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        inst = synthetic_env["instructions"]
        rot = run_rot_audit(
            paths=[inst["root"]],
            db_path=synthetic_env["db_path"],
            out_dir=synthetic_env["out_home"] / "cand_test",
        )
        baseline_rules = [r for f in rot.files for r in f.rules]
        candidate_rules = build_candidate_rules(baseline_rules)

        baseline_grounded_ids = {r.rule_id for r in baseline_rules if r.status == "ACTIVE_GROUNDED"}
        baseline_active_unprov_ids = {
            r.rule_id for r in baseline_rules if r.status == "ACTIVE_UNPROVENANCED"
        }
        candidate_ids = {r.rule_id for r in candidate_rules}

        # 100% of ACTIVE_GROUNDED and ACTIVE_UNPROVENANCED rules preserved
        assert baseline_grounded_ids.issubset(candidate_ids)
        assert baseline_active_unprov_ids.issubset(candidate_ids)

        # Duplicates and un-hit stale orphans removed
        assert not any(r.status == "DUPLICATE" for r in candidate_rules)
        assert not any(r.status == "STALE_ORPHAN" and r.telemetry_hits == 0 for r in candidate_rules)

        # Total candidate tokens strictly less than baseline
        assert sum(r.tokens for r in candidate_rules) < sum(r.tokens for r in baseline_rules)

    def test_run_shadow_replay_deterministic_promote_and_artifacts(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        inst = synthetic_env["instructions"]
        out_dir = synthetic_env["out_home"] / "runs" / "run-shadow-unit"
        rot = run_rot_audit(
            paths=[inst["root"]],
            db_path=synthetic_env["db_path"],
            out_dir=out_dir,
        )
        suite = build_personal_eval_suite(
            db_path=synthetic_env["db_path"],
            out_path=out_dir / "personal_eval_suite.jsonl",
            instruction_tokens=rot.total_tokens,
        )

        report = run_shadow_replay(
            rot_report=rot,
            eval_suite=suite,
            out_dir=out_dir,
            live=False,
            db_path=synthetic_env["db_path"],
            out_home=synthetic_env["out_home"],
        )

        assert isinstance(report, ShadowReplayReport)
        assert report.mode == "deterministic"
        assert report.tasks_evaluated == suite.task_count
        assert report.verdict == "PROMOTE"
        assert report.avg_grounded_recall == 1.0
        assert report.candidate_tokens < report.baseline_tokens
        assert report.token_reduction_pct > 0.0
        assert report.signal_density_lift_pct > 0.0
        assert report.composite_delta > 0.0
        assert len(report.results) == suite.task_count
        assert all(isinstance(r, TaskReplayResult) for r in report.results)

        gate_map = {g["gate"]: g["passed"] for g in report.gate_checks}
        assert gate_map["grounded_recall_100"] is True
        assert gate_map["positive_token_savings"] is True
        assert gate_map["positive_signal_lift"] is True
        assert gate_map["zero_ezra_leak"] is True

        # Trace artifacts written inside isolated out_dir + out_home (no em dashes, no EZRA data leaks)
        replay_json = out_dir / "shadow_replay.json"
        replay_jsonl = out_dir / "shadow_replay_tasks.jsonl"
        latest_replay = synthetic_env["out_home"] / "latest_shadow_replay.json"
        assert replay_json.exists()
        assert replay_jsonl.exists()
        assert latest_replay.exists()

        for fp in (replay_json, replay_jsonl, latest_replay):
            raw = fp.read_text(encoding="utf-8")
            assert EM_DASH not in raw, f"Em dash found in {fp.name}"

        jsonl_lines = [ln for ln in replay_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(jsonl_lines) == suite.task_count
        assert not is_ezra_path(replay_jsonl.read_text(encoding="utf-8"))

    def test_run_shadow_replay_rejects_when_grounded_rule_dropped(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        inst = synthetic_env["instructions"]
        out_dir = synthetic_env["out_home"] / "runs" / "run-shadow-reject-grounded"
        rot = run_rot_audit(
            paths=[inst["root"]],
            db_path=synthetic_env["db_path"],
            out_dir=out_dir,
        )
        suite = build_personal_eval_suite(
            db_path=synthetic_env["db_path"],
            out_path=out_dir / "personal_eval_suite.jsonl",
            instruction_tokens=rot.total_tokens,
        )

        # Deliberately drop all ACTIVE_GROUNDED rules from the candidate rule set
        baseline_rules = [r for f in rot.files for r in f.rules]
        broken_candidates = [r for r in baseline_rules if r.status != "ACTIVE_GROUNDED"]
        assert len(broken_candidates) < len(baseline_rules)

        report = run_shadow_replay(
            rot_report=rot,
            eval_suite=suite,
            out_dir=out_dir,
            live=False,
            db_path=synthetic_env["db_path"],
            candidate_rules=broken_candidates,
            out_home=synthetic_env["out_home"],
        )

        assert report.verdict == "REJECT"
        assert report.avg_grounded_recall < 1.0
        gate_map = {g["gate"]: g["passed"] for g in report.gate_checks}
        assert gate_map["grounded_recall_100"] is False

    def test_run_shadow_replay_rejects_on_employer_leak(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        inst = synthetic_env["instructions"]
        out_dir = synthetic_env["out_home"] / "runs" / "run-shadow-reject-employer"
        rot = run_rot_audit(
            paths=[inst["root"]],
            db_path=synthetic_env["db_path"],
            out_dir=out_dir,
        )
        suite = build_personal_eval_suite(
            db_path=synthetic_env["db_path"],
            out_path=out_dir / "personal_eval_suite.jsonl",
            instruction_tokens=rot.total_tokens,
        )
        suite.tasks.append(
            EvalTask(
                task_id="leak-shadow-1",
                source="test",
                category="error_recovery",
                prompt_summary="Employer helloezra Adecco tenant sync failure",
                difficulty="hard",
                historical_model="claude-opus-4-6",
                historical_dq=0.45,
                failure_signal="ezra_sso_timeout",
                created_at="2026-12-16T00:00:00Z",
            )
        )
        suite.task_count = len(suite.tasks)

        report = run_shadow_replay(
            rot_report=rot,
            eval_suite=suite,
            out_dir=out_dir,
            live=False,
            db_path=synthetic_env["db_path"],
            out_home=synthetic_env["out_home"],
        )

        assert report.verdict == "REJECT"
        gate_map = {g["gate"]: g["passed"] for g in report.gate_checks}
        assert gate_map["zero_ezra_leak"] is False

    def test_run_shadow_replay_live_mode_graceful_fallback(
        self, synthetic_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        inst = synthetic_env["instructions"]
        out_dir = synthetic_env["out_home"] / "runs" / "run-shadow-live-fallback"
        rot = run_rot_audit(
            paths=[inst["root"]],
            db_path=synthetic_env["db_path"],
            out_dir=out_dir,
        )
        suite = build_personal_eval_suite(
            db_path=synthetic_env["db_path"],
            out_path=out_dir / "personal_eval_suite.jsonl",
            instruction_tokens=rot.total_tokens,
        )

        def _fake_run(*_args: Any, **_kwargs: Any) -> Any:
            raise FileNotFoundError("gemini-api binary unavailable in test sandbox")

        monkeypatch.setattr(shadow_replay_mod.subprocess, "run", _fake_run)

        report = run_shadow_replay(
            rot_report=rot,
            eval_suite=suite,
            out_dir=out_dir,
            live=True,
            limit=3,
            db_path=synthetic_env["db_path"],
            out_home=synthetic_env["out_home"],
        )

        # Graceful degradation to deterministic without error
        assert report.mode == "deterministic"
        assert report.verdict == "PROMOTE"
        assert report.tasks_evaluated == suite.task_count

    def test_compile_harness_and_dashboard_render_phase2_scorecard(
        self, synthetic_env: dict[str, Any]
    ) -> None:
        inst = synthetic_env["instructions"]
        receipt = compile_harness(
            paths=[inst["root"]],
            skill_dirs=[synthetic_env["skills_dir"]],
            db_path=synthetic_env["db_path"],
            compiler_db=synthetic_env["compiler_db"],
            out_home=synthetic_env["out_home"],
        )

        run_dir = Path(receipt.run_dir)
        assert (run_dir / "shadow_replay.json").exists()
        assert (run_dir / "shadow_replay_tasks.jsonl").exists()
        assert (synthetic_env["out_home"] / "latest_shadow_replay.json").exists()

        html_text = Path(receipt.report_html_path).read_text(encoding="utf-8")
        md_text = Path(receipt.report_md_path).read_text(encoding="utf-8")

        # Phase 2 Shadow-Replay A/B Scorecard rendered in both HTML and Markdown
        assert "Shadow-Replay" in html_text
        assert "PROMOTE" in html_text
        assert "Shadow-Replay" in md_text
        assert "PROMOTE" in md_text
        assert EM_DASH not in html_text
        assert EM_DASH not in md_text

        # Backward-compatible rendering without shadow_replay argument still works cleanly
        legacy_md = render_markdown_report(receipt)
        legacy_html = render_html_dashboard(receipt)
        assert EM_DASH not in legacy_md
        assert EM_DASH not in legacy_html


class TestCliSmoke:
    def test_cli_help_smoke(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "harness_compiler", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "compile" in proc.stdout
        assert "audit" in proc.stdout
        assert "backfill-top100" in proc.stdout
        assert "shadow-replay" in proc.stdout
        assert EM_DASH not in proc.stdout

        sub_proc = subprocess.run(
            [sys.executable, "-m", "harness_compiler", "shadow-replay", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert sub_proc.returncode == 0, sub_proc.stderr
        assert "--live" in sub_proc.stdout
        assert "--limit" in sub_proc.stdout
        assert "--model" in sub_proc.stdout
        assert EM_DASH not in sub_proc.stdout

    def test_cli_compile_json_on_temp_fixture(self, synthetic_env: dict[str, Any]) -> None:
        inst = synthetic_env["instructions"]
        out_home = synthetic_env["tmp_path"] / "cli_out_home"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness_compiler",
                "compile",
                "--paths",
                str(inst["root"]),
                "--skill-dirs",
                str(synthetic_env["skills_dir"]),
                "--db",
                str(synthetic_env["db_path"]),
                "--out-home",
                str(out_home),
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert EM_DASH not in proc.stdout
        payload = json.loads(proc.stdout)
        assert payload["passed_verify_before_commit"] is True
        assert payload["rot_report"]["scanned_files"] == 3
        assert payload["skill_report"]["total_skills"] == 7
        assert (out_home / "latest_report.html").exists()
        assert (out_home / "latest_shadow_replay.json").exists()
        assert (out_home / "harness_compiler.db").exists()
        for section_key in ("rot_report", "eval_suite", "skill_report", "paper_proposals"):
            assert not is_ezra_path(json.dumps(payload[section_key]))

        # Verify `shadow-replay --json` reads back latest_receipt.json cleanly in deterministic mode
        replay_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness_compiler",
                "shadow-replay",
                "--out-home",
                str(out_home),
                "--db",
                str(synthetic_env["db_path"]),
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert replay_proc.returncode == 0, replay_proc.stderr
        assert EM_DASH not in replay_proc.stdout
        replay_payload = json.loads(replay_proc.stdout)
        assert replay_payload["mode"] == "deterministic"
        assert replay_payload["verdict"] == "PROMOTE"
        assert replay_payload["avg_grounded_recall"] == 1.0
        assert replay_payload["token_reduction_pct"] > 0.0
        assert not is_ezra_path(json.dumps(replay_payload["results"]))

        # Verify `status --json` reads back the isolated compiler_db cleanly
        status_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness_compiler",
                "status",
                "--compiler-db",
                str(out_home / "harness_compiler.db"),
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert status_proc.returncode == 0, status_proc.stderr
        assert EM_DASH not in status_proc.stdout
        status_payload = json.loads(status_proc.stdout)
        assert status_payload["run_count"] == 1
        assert status_payload["runs"][0]["run_id"] == payload["run_id"]


class TestAntigravityConvergence:
    """Phase 3 tests: substrate-backed convergence into an Antigravity plugin."""

    def _seed_substrate(self, tmp_path: Path, verdict: str = "PROMOTE") -> dict[str, Path]:
        out_home = tmp_path / "compiler_home"
        out_home.mkdir()
        (out_home / "latest_receipt.json").write_text(
            json.dumps({"run_id": "run-test-agy-001"}), encoding="utf-8"
        )
        (out_home / "latest_shadow_replay.json").write_text(
            json.dumps(
                {
                    "run_id": "replay-test-agy-001",
                    "verdict": verdict,
                    "token_reduction_pct": 21.76,
                    "avg_grounded_recall": 1.0,
                }
            ),
            encoding="utf-8",
        )

        claude_home = tmp_path / "claude_home"
        (claude_home / "rules").mkdir(parents=True)
        (claude_home / "skills" / "custom-audit" / "scripts").mkdir(parents=True)
        (claude_home / "skills" / "already-installed").mkdir(parents=True)
        (claude_home / "skills" / "ezra-secret").mkdir(parents=True)
        (claude_home / "commands").mkdir(parents=True)
        (claude_home / "agents").mkdir(parents=True)

        (claude_home / "CLAUDE.md").write_text(
            "# CLAUDE.md\n\nThis file provides guidance to Claude Code.\n\n"
            "## Core Principles\n"
            "- Sovereignty by design \u2014 all data stays local.\n\n"
            "## Company Copilot first\n"
            "For EZRA tasks use helloezra.com and Dico-Angelo_TAG.\n",
            encoding="utf-8",
        )
        (claude_home / "rules" / "gotchas.md").write_text(
            "# Gotchas\n\n## SQLite\nUse upsert instead of INSERT OR REPLACE.\n\n"
            "## Skills\nClaude Code only section.\n",
            encoding="utf-8",
        )
        (claude_home / "rules" / "browser-lanes.md").write_text(
            "# Browser lanes\nUse mcp__claude-in-chrome__foo.\n\n"
            "## Gotcha: DevTools\nRun cdp-unlock to clear profile lock.\n",
            encoding="utf-8",
        )
        (claude_home / "skills" / "custom-audit" / "SKILL.md").write_text(
            "# Custom Audit\n\nAudit personal repository architecture cleanly.\nRun on $ARGUMENTS.\n",
            encoding="utf-8",
        )
        (claude_home / "skills" / "custom-audit" / "scripts" / "check.sh").write_text(
            "#!/bin/sh\necho ok\n", encoding="utf-8"
        )
        (claude_home / "skills" / "already-installed" / "SKILL.md").write_text(
            "---\nname: already-installed\ndescription: Existing skill.\n---\nBody\n",
            encoding="utf-8",
        )
        (claude_home / "skills" / "ezra-secret" / "SKILL.md").write_text(
            "---\nname: ezra-secret\ndescription: Employer skill.\n---\nBody\n",
            encoding="utf-8",
        )
        (claude_home / "skills" / "ECC-VENDORED.md").write_text("# Vendored note\n", encoding="utf-8")
        (claude_home / "skills" / "flow-shield.md").write_text(
            "---\nname: flow-shield\ndescription: Protect focus states\n---\nKeep focus.\n",
            encoding="utf-8",
        )
        (claude_home / "commands" / "deep-research.md").write_text(
            "Run deep local research on $ARGUMENTS with $1.\n", encoding="utf-8"
        )
        (claude_home / "commands" / "ezra-sync.md").write_text(
            "Employer sync command.\n", encoding="utf-8"
        )
        (claude_home / "agents" / "research.md").write_text(
            "---\nname: research\ndescription: Custom researcher\ntools: Read, Bash, WebSearch, CustomTool\nmodel: opus\n---\n"
            "Research carefully.\n",
            encoding="utf-8",
        )

        # Fake existing Antigravity skill root + local MCP script
        existing_skills = tmp_path / "existing_skills"
        (existing_skills / "already-installed").mkdir(parents=True)
        (existing_skills / "already-installed" / "SKILL.md").write_text(
            "---\nname: already-installed\ndescription: Installed.\n---\n", encoding="utf-8"
        )
        live_script = tmp_path / "grok_server.py"
        live_script.write_text("print('ok')\n", encoding="utf-8")

        claude_json = tmp_path / "claude.json"
        claude_json.write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "grok-imagine": {
                            "type": "stdio",
                            "command": "python3",
                            "args": [str(live_script)],
                            "env": {"XAI_API_KEY": "secret-test-value-999", "PASS": "${PASS}"},
                        },
                        "higgsfield": {"type": "http", "url": "https://mcp.higgsfield.ai/mcp"},
                        "MCP_DOCKER": {"command": "docker", "args": ["mcp", "gateway", "run"]},
                        "gong": {"type": "stdio", "command": "python3", "args": ["gong.py"]},
                        "legacy-sse": {"type": "sse", "url": "https://example.com/sse"},
                        "broken-local": {"command": "python3", "args": ["/nonexistent/server.py"]},
                    }
                }
            ),
            encoding="utf-8",
        )

        return {
            "out_home": out_home,
            "claude_home": claude_home,
            "claude_json": claude_json,
            "plugins_root": tmp_path / "plugins",
            "existing_skills": existing_skills,
            "agy_mcp_config": tmp_path / "agy_mcp.json",
        }

    def test_refuses_export_when_not_promote(self, tmp_path: Path) -> None:
        from harness_compiler.agy_exporter import export_antigravity_plugin

        env = self._seed_substrate(tmp_path, verdict="HOLD")
        with pytest.raises(ValueError, match="Verify-Before-Commit gate refused"):
            export_antigravity_plugin(
                out_home=env["out_home"],
                plugins_root=env["plugins_root"],
                claude_home=env["claude_home"],
                claude_json=env["claude_json"],
                agy_mcp_config=env["agy_mcp_config"],
                extra_skill_roots=[env["existing_skills"]],
            )

    def test_converges_full_plugin_cleanly_and_idempotently(self, tmp_path: Path) -> None:
        from harness_compiler.agy_exporter import export_antigravity_plugin

        env = self._seed_substrate(tmp_path, verdict="PROMOTE")
        report = export_antigravity_plugin(
            plugin_name="sovereign-harness",
            out_home=env["out_home"],
            plugins_root=env["plugins_root"],
            claude_home=env["claude_home"],
            claude_json=env["claude_json"],
            agy_mcp_config=env["agy_mcp_config"],
            extra_skill_roots=[env["existing_skills"]],
        )
        pdir = Path(report.plugin_dir)
        assert all(c["passed"] for c in report.validation_checks)
        assert "harness-compiler" in report.skills_converged
        assert "custom-audit" in report.skills_converged
        assert "flow-shield" in report.skills_converged
        assert "already-installed" not in report.skills_converged
        assert "ezra-secret" not in report.skills_converged
        assert report.commands_converged == ["deep-research"]
        assert report.agents_converged == ["claude-research"]
        assert report.mcps_converged == ["grok-imagine", "higgsfield"]

        # Verify rules stripped EZRA, Claude-only sections, and em dashes
        agents_rule = (pdir / "rules" / "AGENTS.md").read_text(encoding="utf-8")
        assert "helloezra.com" not in agents_rule
        assert "Company Copilot first" not in agents_rule
        assert "Claude Code only section" not in agents_rule
        assert EM_DASH not in agents_rule
        assert (pdir / "rules" / "browser-devtools-gotcha.md").exists()

        # Verify skill script copied and placeholders rewritten
        assert (pdir / "skills" / "custom-audit" / "scripts" / "check.sh").exists()
        cmd_md = (pdir / "skills" / "deep-research" / "SKILL.md").read_text(encoding="utf-8")
        assert "$ARGUMENTS" not in cmd_md
        assert "$1" not in cmd_md

        # Verify agent tool mapping + dropped unknown tool tracked
        agent_md = (pdir / "agents" / "claude-research.md").read_text(encoding="utf-8")
        assert "subagent: true" in agent_md
        assert "mainAgent: false" in agent_md
        assert "read_file, run_command, manage_task, search_web" in agent_md
        assert "model:" not in agent_md
        assert report.dropped_agent_tools == [{"agent": "claude-research", "dropped_tools": ["CustomTool"]}]

        # Verify MCP schema stripped disallowed keys and secrets did not leak into manifest
        mcp_cfg = json.loads((pdir / "mcp_config.json").read_text(encoding="utf-8"))
        assert "type" not in mcp_cfg["mcpServers"]["grok-imagine"]
        assert "PASS" not in mcp_cfg["mcpServers"]["grok-imagine"]["env"]
        assert mcp_cfg["mcpServers"]["grok-imagine"]["env"]["XAI_API_KEY"] == "secret-test-value-999"
        manifest_text = Path(report.manifest_path).read_text(encoding="utf-8")
        assert "secret-test-value-999" not in manifest_text

        # Idempotent second run produces identical counts
        report2 = export_antigravity_plugin(
            plugin_name="sovereign-harness",
            out_home=env["out_home"],
            plugins_root=env["plugins_root"],
            claude_home=env["claude_home"],
            claude_json=env["claude_json"],
            agy_mcp_config=env["agy_mcp_config"],
            extra_skill_roots=[env["existing_skills"]],
        )
        assert report2.skills_converged == report.skills_converged
        assert report2.mcps_converged == report.mcps_converged

    def test_progressive_rule_split_and_skillos_budget_packer(self, tmp_path: Path) -> None:
        from harness_compiler.agy_exporter import export_antigravity_plugin

        env = self._seed_substrate(tmp_path, verdict="PROMOTE")
        # Add meta-vengine repo-specific sections to CLAUDE.md
        (env["claude_home"] / "CLAUDE.md").write_text(
            "# CLAUDE.md\n\nThis file provides guidance to Claude Code when working with the meta-vengine codebase.\n\n"
            "## Overview\nMeta-vengine routing details.\n\n"
            "## Commands\n`uni-ai` command list.\n\n"
            "## Grok Bot / Ledger handoff\nAlways append to ~/Desktop/LEDGER_HANDOFF_BACK.md.\n",
            encoding="utf-8",
        )
        report = export_antigravity_plugin(
            plugin_name="sovereign-harness",
            out_home=env["out_home"],
            plugins_root=env["plugins_root"],
            claude_home=env["claude_home"],
            claude_json=env["claude_json"],
            agy_mcp_config=env["agy_mcp_config"],
            extra_skill_roots=[env["existing_skills"]],
            max_skills=2,
            max_desc_chars=60,
        )
        pdir = Path(report.plugin_dir)
        assert all(c["passed"] for c in report.validation_checks)
        # Progressive rule split verified
        assert (pdir / "rules" / "meta-vengine.md").exists()
        mv_rule = (pdir / "rules" / "meta-vengine.md").read_text(encoding="utf-8")
        assert "trigger: model_decision" in mv_rule
        assert "## Overview" in mv_rule
        agents_rule = (pdir / "rules" / "AGENTS.md").read_text(encoding="utf-8")
        assert "## Overview" not in agents_rule
        assert "LEDGER_HANDOFF_BACK.md" in agents_rule

        # Budget cap verified: 1 native + 1 top-ranked active, rest archived to index
        active_total = len(report.skills_converged) + len(report.commands_converged)
        assert active_total == 2
        assert len(report.skills_archived_to_index) == 2
        idx_file = pdir / "skills" / "harness-compiler" / "references" / "archived_workflows.md"
        assert idx_file.exists()
        idx_text = idx_file.read_text(encoding="utf-8")
        for slug in report.skills_archived_to_index:
            assert f"`{slug}`" in idx_text

    def test_cli_export_agy_help(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "harness_compiler", "export-agy", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "--plugin-name" in proc.stdout
        assert "--max-skills" in proc.stdout
        assert "--force" in proc.stdout

