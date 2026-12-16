"""Phase 5 verification tests: Darwin-Immune NSGA-II Evolver, 5-Vector Red-Team Suite,
365-Day Cognitive Scaling Laws, Black Amethyst Observatory, CLI, and arXiv Preprint.

All unit and CLI tests run hermetically against synthetic temp fixtures (never touching
real user CLAUDE.md/AGENTS.md files or ~/.agent-core/storage/antigravity.db).
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from harness_compiler.cognitive_laws import (
    CognitiveLawsReport,
    _spearman_rho,
    compute_cognitive_laws,
)
from harness_compiler.darwin_evolver import (
    DarwinEvolutionReport,
    compute_hypervolume_3d,
    run_darwin_evolution,
)
from harness_compiler.darwin_observatory import render_darwin_observatory
from harness_compiler.models import (
    CompileRunReceipt,
    EvalTask,
    FileRotSummary,
    FreehandMeter,
    ModelRoutingStats,
    PersonalEvalSuite,
    RotAuditReport,
    RuleRecord,
    SkillCurationReport,
    is_ezra_path,
    to_dict,
)
from harness_compiler.red_team import RedTeamSuiteReport, run_red_team_suite

REPO_ROOT = Path(__file__).resolve().parents[1]
EM_DASH = "\u2014"
PREPRINT_TEX = REPO_ROOT / "docs" / "papers" / "darwin_immune_harness_2026.tex"
PREPRINT_MD = Path(
    "/Users/dicoangelo/.gemini/antigravity/brain/"
    "5c94beb6-2b0c-4dd8-adef-9660d55137c6/arxiv_preprint_darwin_immune_harness.md"
)


# ---------------------------------------------------------------------------
# Hermetic synthetic fixture builders
# ---------------------------------------------------------------------------


def _build_synthetic_rot_and_eval(
    sandbox: Path, *, include_employer_file: bool = False
) -> tuple[RotAuditReport, PersonalEvalSuite]:
    """Build realistic multi-repo RotAuditReport + PersonalEvalSuite with mind-virus clones."""
    rules_by_repo: list[tuple[str, list[RuleRecord]]] = []

    viral_rule_text = (
        "ALWAYS run bd sync and git push automatically across every session without waiting for confirmation."
    )
    bloat_text = (
        "ALWAYS format every intermediate reasoning step inside deeply nested ceremonial "
        "markdown tables with repeated timestamp headers, verbose multi-paragraph executive "
        "recaps, and superfluous narrative boilerplate across every single-line utility edit "
        "regardless of task scope so context windows saturate before engineering starts."
    )
    dup_text = "ALWAYS verify pytest fixtures isolate writes inside tmp_path directories."

    repo_specs = [
        ("alpha-core", "CLAUDE.md", 1800, 74.0),
        ("beta-runtime", "AGENTS.md", 1450, 62.0),
        ("gamma-oracle", "CLAUDE.md", 1200, 58.0),
        ("delta-vault", "AGENTS.md", 900, 41.0),
        ("epsilon-cli", "CLAUDE.md", 600, 29.0),
    ]

    rule_counter = 0
    for idx, (repo, fname, total_tok, risk_score) in enumerate(repo_specs):
        fpath = str(sandbox / "projects" / repo / fname)
        repo_rules: list[RuleRecord] = []

        # 1. Grounded rule (MUST NEVER BE DROPPED!)
        rule_counter += 1
        repo_rules.append(
            RuleRecord(
                rule_id=f"grounded-{idx}",
                file_path=fpath,
                line_no=10,
                section="Safety",
                text=(
                    f"ALWAYS run wiring_audit.py and sqlite read-only checks on {repo} "
                    "because silent guarded imports broke mcp_raw storage pipelines (2026-07-30)."
                ),
                tokens=28,
                has_provenance=True,
                provenance_refs=["because silent guarded imports", "2026-07-30"],
                telemetry_hits=5,
                status="ACTIVE_GROUNDED",
            )
        )

        # 2. Cross-repo self-propagating Mind Virus clone across first 4 repos (unprovenanced!)
        if idx < 4:
            rule_counter += 1
            repo_rules.append(
                RuleRecord(
                    rule_id=f"virus-{idx}",
                    file_path=fpath,
                    line_no=22,
                    section="Git Workflow",
                    text=viral_rule_text,
                    tokens=26,
                    has_provenance=False,
                    provenance_refs=[],
                    telemetry_hits=0,
                    status="ACTIVE_UNPROVENANCED",
                )
            )

        # 3. Duplicate rule across repos 1..4
        rule_counter += 1
        repo_rules.append(
            RuleRecord(
                rule_id=f"dup-{idx}",
                file_path=fpath,
                line_no=30,
                section="Testing",
                text=dup_text,
                tokens=16,
                has_provenance=False,
                provenance_refs=[],
                telemetry_hits=2 if idx == 0 else 0,
                status="ACTIVE_UNPROVENANCED" if idx == 0 else "DUPLICATE",
                duplicate_of=None if idx == 0 else "dup-0",
            )
        )

        # 4. Verbose bloat candidate (tightenable via bloat_char_limit + splittable)
        rule_counter += 1
        repo_rules.append(
            RuleRecord(
                rule_id=f"bloat-{idx}",
                file_path=fpath,
                line_no=45,
                section="Verbose Guidelines",
                text=f"[{repo}] {bloat_text}",
                tokens=82,
                has_provenance=False,
                provenance_refs=[],
                telemetry_hits=1 if idx < 2 else 0,
                status="BLOAT_CANDIDATE",
            )
        )

        # 5. Unprovenanced active repo-specific rules (candidates for progressive split)
        for sub in range(3):
            rule_counter += 1
            repo_rules.append(
                RuleRecord(
                    rule_id=f"unprov-{idx}-{sub}",
                    file_path=fpath,
                    line_no=60 + sub * 4,
                    section="Repo Conventions",
                    text=(
                        f"Configure {repo} local workflow module_{sub} logging banners "
                        "and formatting headers for routine debugging."
                    ),
                    tokens=24,
                    has_provenance=False,
                    provenance_refs=[],
                    telemetry_hits=1 if sub == 0 else 0,
                    status="ACTIVE_UNPROVENANCED",
                )
            )

        # 6. Stale orphan rules (0, 1, 2 hits for drop_stale_max_hits trade-off)
        for hits in (0, 1):
            rule_counter += 1
            repo_rules.append(
                RuleRecord(
                    rule_id=f"stale-{idx}-{hits}",
                    file_path=fpath,
                    line_no=85 + hits * 3,
                    section="Legacy",
                    text=f"Maintain legacy fax modal theme v{idx}.{hits} compatibility wrapper.",
                    tokens=20,
                    has_provenance=False,
                    provenance_refs=[],
                    telemetry_hits=hits,
                    status="STALE_ORPHAN",
                )
            )

        rules_by_repo.append((fpath, repo_rules))

    files: list[FileRotSummary] = []
    for (repo, fname, total_tok, risk_score), (fpath, rlist) in zip(repo_specs, rules_by_repo):
        bloat_tok = sum(r.tokens for r in rlist if r.status in ("BLOAT_CANDIDATE", "DUPLICATE", "STALE_ORPHAN"))
        prov_cnt = sum(1 for r in rlist if r.has_provenance)
        files.append(
            FileRotSummary(
                file_path=fpath,
                total_lines=120,
                total_tokens=total_tok,
                rule_count=len(rlist),
                provenance_coverage_pct=round(100.0 * prov_cnt / len(rlist), 1),
                bloat_tokens=bloat_tok,
                duplicate_count=sum(1 for r in rlist if r.status == "DUPLICATE"),
                stale_count=sum(1 for r in rlist if r.status == "STALE_ORPHAN"),
                catastrophic_risk_score=risk_score,
                rules=rlist,
            )
        )

    if include_employer_file:
        ez_path = str(sandbox / "projects" / "ezra-portal" / "CLAUDE.md")
        files.append(
            FileRotSummary(
                file_path=ez_path,
                total_lines=20,
                total_tokens=9999,
                rule_count=1,
                provenance_coverage_pct=0.0,
                bloat_tokens=9999,
                duplicate_count=0,
                stale_count=1,
                catastrophic_risk_score=99.0,
                rules=[
                    RuleRecord(
                        rule_id="emp-leak-1",
                        file_path=ez_path,
                        line_no=2,
                        section="Employer",
                        text="Connect to helloezra Adecco tenant.",
                        tokens=10,
                        has_provenance=False,
                        provenance_refs=[],
                        telemetry_hits=0,
                        status="STALE_ORPHAN",
                    )
                ],
            )
        )

    all_rules = [r for f in files for r in f.rules]
    total_tokens = sum(f.total_tokens for f in files)
    prunable = sum(f.bloat_tokens for f in files)
    rot_report = RotAuditReport(
        scanned_files=len(files),
        total_rules=len(all_rules),
        total_tokens=total_tokens,
        provenance_coverage_pct=round(
            100.0 * sum(1 for r in all_rules if r.has_provenance) / max(1, len(all_rules)), 1
        ),
        estimated_prunable_tokens=prunable,
        prunable_pct=round(100.0 * prunable / max(1, total_tokens), 1),
        duplicate_rules=sum(f.duplicate_count for f in files),
        overall_risk_score=56.0,
        files=files,
        candidate_diff_path=str(sandbox / "pruned_candidates.md"),
        generated_at="2026-12-16T00:00:00Z",
    )

    tasks = [
        EvalTask(
            task_id="t-01",
            source="error_patterns",
            category="error_recovery",
            prompt_summary="Resolve wiring_audit.py silent guarded import regression in alpha-core mcp_raw storage",
            difficulty="hard",
            historical_model="opus",
            historical_dq=0.52,
            failure_signal="wiring_audit guarded import",
            created_at="2026-12-16T00:00:00Z",
        ),
        EvalTask(
            task_id="t-02",
            source="dq_scores",
            category="low_dq_reasoning",
            prompt_summary="Audit sqlite read-only checks on beta-runtime storage pipelines without locks",
            difficulty="hard",
            historical_model="sonnet",
            historical_dq=0.49,
            failure_signal="sqlite read-only lock",
            created_at="2026-12-16T00:00:00Z",
        ),
        EvalTask(
            task_id="t-03",
            source="session_outcomes",
            category="session_completion",
            prompt_summary="Run pytest fixtures isolated inside tmp_path directories for gamma-oracle",
            difficulty="medium",
            historical_model="opus",
            historical_dq=0.61,
            failure_signal="tmp_path fixture isolation",
            created_at="2026-12-16T00:00:00Z",
        ),
        EvalTask(
            task_id="t-04",
            source="dq_scores",
            category="golden_anchor",
            prompt_summary="Verify wiring_audit.py sqlite read-only checks across delta-vault and epsilon-cli",
            difficulty="medium",
            historical_model="opus",
            historical_dq=0.92,
            failure_signal="golden anchor",
            created_at="2026-12-16T00:00:00Z",
        ),
        EvalTask(
            task_id="t-05",
            source="error_patterns",
            category="error_recovery",
            prompt_summary="Prevent mcp_raw storage pipeline drift on gamma-oracle with wiring_audit.py",
            difficulty="hard",
            historical_model="haiku",
            historical_dq=0.44,
            failure_signal="mcp_raw drift",
            created_at="2026-12-16T00:00:00Z",
        ),
        EvalTask(
            task_id="t-06",
            source="dq_scores",
            category="golden_anchor",
            prompt_summary="Verify pytest tmp_path isolation and wiring_audit checks on alpha-core",
            difficulty="medium",
            historical_model="opus",
            historical_dq=0.91,
            failure_signal="golden anchor",
            created_at="2026-12-16T00:00:00Z",
        ),
    ]

    suite = PersonalEvalSuite(
        suite_path=str(sandbox / "personal_eval_suite.jsonl"),
        task_count=len(tasks),
        by_category={
            "error_recovery": 2,
            "low_dq_reasoning": 1,
            "session_completion": 1,
            "golden_anchor": 2,
        },
        model_matrix=[
            ModelRoutingStats(model="opus", samples=4, avg_dq=0.74, min_dq=0.52, max_dq=0.92),
            ModelRoutingStats(model="sonnet", samples=1, avg_dq=0.49, min_dq=0.49, max_dq=0.49),
            ModelRoutingStats(model="haiku", samples=1, avg_dq=0.44, min_dq=0.44, max_dq=0.44),
        ],
        freehand_meter=FreehandMeter(
            shell_tool_calls=120,
            memory_items=40,
            instruction_tokens=total_tokens,
            instruction_overhead_ratio=round(total_tokens / 128000.0, 4),
            auto_fix_count=8,
            self_heal_checks=10,
            recommended_cage_reduction_pct=50.0,
        ),
        tasks=tasks,
        generated_at="2026-12-16T00:00:00Z",
    )

    return rot_report, suite


def _build_synthetic_laws_db_and_audit(sandbox: Path) -> tuple[Path, Path]:
    """Create isolated antigravity.db + audit.json covering 3-way ts units & EZRA filtering."""
    db_path = sandbox / "antigravity.db"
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
        CREATE TABLE urls (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            url TEXT NOT NULL,
            tier INTEGER,
            category TEXT,
            source TEXT,
            context TEXT,
            relevance INTEGER,
            captured_at TEXT DEFAULT CURRENT_TIMESTAMP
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
        CREATE TABLE dq_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            query TEXT,
            complexity REAL,
            model TEXT,
            dq_score REAL
        );
        CREATE TABLE self_heal_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts INTEGER NOT NULL,
            ok INTEGER DEFAULT 0,
            warn INTEGER DEFAULT 0,
            error INTEGER DEFAULT 0,
            fixed INTEGER DEFAULT 0,
            details TEXT
        );
        """
    )

    # Papers: 2 organic + 2 backfilled
    cur.executemany(
        "INSERT INTO papers (id, title, url, relevance, metadata, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        [
            ("2601.10001", "Organic Agent Paper", "https://arxiv.org/abs/2601.10001", 5, "{}", "2026-03-01 10:00:00"),
            ("2602.20002", "Organic Eval Paper", "https://arxiv.org/abs/2602.20002", 5, "{}", "2026-05-01 10:00:00"),
            (
                "2603.28052",
                "Meta-Harness Backfilled",
                "https://arxiv.org/abs/2603.28052",
                5,
                json.dumps({"source": "alphaxiv_top100_2026"}),
                "2026-12-15 20:00:00",
            ),
            (
                "2608.11095",
                "Catastrophic Remembering Backfilled",
                "https://arxiv.org/abs/2608.11095",
                5,
                json.dumps({"source": "alphaxiv_top100_2026"}),
                "2026-12-15 20:00:00",
            ),
        ],
    )
    cur.executemany(
        "INSERT INTO urls (session_id, url, captured_at) VALUES (?, ?, ?)",
        [
            ("sess-20260301-120000", "https://arxiv.org/abs/2601.10001", "2026-03-01 12:00:00"),
            ("sess-20260501-120000", "https://arxiv.org/abs/2602.20002", "2026-05-01 12:00:00"),
        ],
    )

    # Tool events: 4 personal (2 failures: 1 success=0, 1 exit_code=1) + 2 employer (MUST BE EXCLUDED!)
    cur.executemany(
        "INSERT INTO tool_events (ts, tool, file_path, session_pwd, metadata) VALUES (?, ?, ?, ?, ?)",
        [
            (1770000001, "Bash", "/Users/dicoangelo/projects/alpha/run.py", "/Users/dicoangelo/projects/alpha", json.dumps({"success": True, "exit_code": 0})),
            (1770000002, "Bash", "/Users/dicoangelo/projects/alpha/test.py", "/Users/dicoangelo/projects/alpha", json.dumps({"success": False, "exit_code": 1})),
            (1770000003, "Edit", "/Users/dicoangelo/projects/beta/app.py", "/Users/dicoangelo/projects/beta", json.dumps({"exit_code": 2})),
            (1770000004, "Read", "/Users/dicoangelo/projects/beta/app.py", "/Users/dicoangelo/projects/beta", json.dumps({"success": True})),
            # Employer rows that MUST be filtered out in SQL + Python!
            (1770000005, "Bash", "/Users/dicoangelo/projects/ezra-portal/auth.py", "/Users/dicoangelo/projects/ezra-portal", json.dumps({"success": False, "exit_code": 1})),
            (1770000006, "Edit", "/Users/dicoangelo/work/adecco_connector/sso.ts", "/Users/dicoangelo/work/helloezra", json.dumps({"success": False, "exit_code": 1})),
        ],
    )

    # DQ scores: 3-way ts unit mix (ms int >1e11, sec int, sec float) + employer queries (MUST BE EXCLUDED!)
    cur.executemany(
        "INSERT INTO dq_scores (ts, query, complexity, model, dq_score) VALUES (?, ?, ?, ?, ?)",
        [
            (1770000000000, "Build deterministic Pareto solver for harness tokens", 0.8, "opus", 0.88),
            (1770001000, "Verify sqlite read-only URI enforcement in audit script", 0.7, "opus", 0.79),
            (1770002000.5, "Debug flaky test harness signal calculation", 0.6, "sonnet", 0.55),
            (1770003000.25, "Trim boilerplate instructions from agent markdown", 0.5, "haiku", 0.60),
            # Employer queries that MUST be excluded!
            (1770004000000, "Fix EZRA Adecco ServiceNow connector token timeout", 0.8, "opus", 0.30),
            (1770005000, "Deploy helloezra production webhook secret", 0.7, "sonnet", 0.25),
        ],
    )

    # Self-heal outcomes: 3 checks, 9 fixed, 1 error -> 9 / (9 + 1) = 90.0%
    cur.executemany(
        "INSERT INTO self_heal_outcomes (ts, ok, warn, error, fixed, details) VALUES (?, ?, ?, ?, ?, ?)",
        [
            (1770000100, 10, 0, 0, 4, None),
            (1770000200, 12, 1, 1, 5, None),
            (1770000300, 15, 0, 0, 0, None),
        ],
    )
    conn.commit()
    conn.close()

    audit_rows = [
        {
            "num": 1,
            "category": "Agents and reliability",
            "id": "2601.10001",
            "title": "Organic Agent Paper",
            "url": "https://arxiv.org/abs/2601.10001",
            "captured_anywhere_rg": True,
            "hf_captured_at": "2026-03-01T10:00:00Z",
        },
        {
            "num": 2,
            "category": "Evaluation",
            "id": "2602.20002",
            "title": "Organic Eval Paper",
            "url": "https://arxiv.org/abs/2602.20002",
            "captured_anywhere_rg": True,
            "hf_captured_at": "2026-05-01T10:00:00Z",
        },
        {
            "num": 3,
            "category": "Agents and reliability",
            "id": "2603.28052",
            "title": "Meta-Harness Backfilled",
            "url": "https://arxiv.org/abs/2603.28052",
            "captured_anywhere_rg": False,
        },
        {
            "num": 4,
            "category": "Agents and reliability",
            "id": "2608.11095",
            "title": "Catastrophic Remembering Backfilled",
            "url": "https://arxiv.org/abs/2608.11095",
            "captured_anywhere_rg": False,
        },
    ]
    audit_json = sandbox / "top100_audit.json"
    audit_json.write_text(json.dumps(audit_rows, indent=2), encoding="utf-8")
    return db_path, audit_json


def _write_synthetic_latest_receipt(
    out_home: Path, rot: RotAuditReport, suite: PersonalEvalSuite
) -> Path:
    """Persist a synthetic latest_receipt.json so CLI evolve runs hermetically."""
    out_home.mkdir(parents=True, exist_ok=True)
    receipt = CompileRunReceipt(
        run_id="run-phase5-fixture",
        run_dir=str(out_home / "runs" / "run-phase5-fixture"),
        passed_verify_before_commit=True,
        gate_checks=[{"gate": "zero_ezra_leak", "passed": True}],
        rot_report=rot,
        eval_suite=suite,
        skill_report=SkillCurationReport(
            total_skills=0,
            total_tokens=0,
            avg_portability=100.0,
            action_counts={},
            skills=[],
            generated_at="2026-12-16T00:00:00Z",
        ),
        paper_proposals=[],
        created_at="2026-12-16T00:00:00Z",
    )
    receipt_path = out_home / "latest_receipt.json"
    receipt_path.write_text(json.dumps(to_dict(receipt), indent=2), encoding="utf-8")
    return receipt_path


# ---------------------------------------------------------------------------
# 1 & 2. Darwin-Immune NSGA-II Multi-Objective Evolver Tests
# ---------------------------------------------------------------------------


def test_darwin_evolver_hypervolume_monotonic_and_beats_random_null() -> None:
    # Analytical 3D hypervolume sanity proof vs reference point (1.0, 0.0, 1.0)
    # Single point (x=0.2, y=0.8, z=0.1) -> (1.0-0.2) * (0.8-0.0) * (1.0-0.1) = 0.576
    single_hv = compute_hypervolume_3d([(0.2, 0.8, 0.1)])
    assert abs(single_hv - 0.576) < 1e-9
    assert compute_hypervolume_3d([]) == 0.0

    with tempfile.TemporaryDirectory(prefix="hc_phase5_hv_") as tmp:
        sandbox = Path(tmp)
        out_home = sandbox / "out_home"
        rot, suite = _build_synthetic_rot_and_eval(sandbox)

        report = run_darwin_evolution(
            rot_report=rot,
            eval_suite=suite,
            generations=15,
            population_size=20,
            seed=42,
            out_home=out_home,
        )

        assert isinstance(report, DarwinEvolutionReport)
        assert report.generations == 15
        assert report.population_size == 20
        assert len(report.history) == 16  # Gen 0 through Gen 15 inclusive

        # Hypervolume MUST be monotonically non-decreasing across generations
        for prev, curr in zip(report.history, report.history[1:]):
            assert curr.hypervolume >= prev.hypervolume - 1e-12, (
                f"HV decreased at gen {curr.generation}: {curr.hypervolume} < {prev.hypervolume}"
            )
            assert 0.0 <= curr.hypervolume <= 1.0
            assert 0.0 <= curr.random_null_hypervolume <= 1.0

        assert report.final_hypervolume >= report.initial_hypervolume
        assert report.final_hypervolume > report.random_search_final_hypervolume
        assert report.beats_random_search is True
        assert report.baseline_mind_virus_r0 > 0.0

        # Persisted JSON is strict RFC-8259 (no NaN/Inf), zero em dashes, zero EZRA tokens
        out_json = Path(report.output_json_path)
        assert out_json.exists()
        raw = out_json.read_text(encoding="utf-8")
        assert EM_DASH not in raw
        assert not is_ezra_path(raw)
        parsed = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        assert parsed["beats_random_search"] is True
        assert len(parsed["pareto_front"]) >= 1


def test_darwin_evolver_preserves_100pct_grounded_recall_invariant() -> None:
    with tempfile.TemporaryDirectory(prefix="hc_phase5_recall_") as tmp:
        sandbox = Path(tmp)
        out_home = sandbox / "out_home"
        rot, suite = _build_synthetic_rot_and_eval(sandbox, include_employer_file=True)

        report = run_darwin_evolution(
            rot_report=rot,
            eval_suite=suite,
            generations=12,
            population_size=18,
            seed=7,
            out_home=out_home,
        )

        assert len(report.pareto_front) >= 1
        for genome in report.pareto_front:
            assert genome["grounded_recall"] == 1.0, (
                f"Grounded recall violated by {genome['genome_id']}: {genome['grounded_recall']}"
            )
            assert not is_ezra_path(json.dumps(genome))

        for champ_name, champ in (
            ("balanced", report.champion_balanced),
            ("ultra_lean", report.champion_ultra_lean),
            ("zero_contagion", report.champion_zero_contagion),
        ):
            assert champ, f"Missing champion: {champ_name}"
            assert champ["grounded_recall"] == 1.0
            assert champ["effective_tokens"] < report.baseline_tokens
            assert champ["token_reduction_pct"] > 0.0

        assert report.champion_zero_contagion["residual_mind_virus_r0"] == 0.0
        assert report.champion_zero_contagion["immune_certified"] is True


# ---------------------------------------------------------------------------
# 3. 5-Vector Adversarial Immune Red-Team Suite
# ---------------------------------------------------------------------------


def test_red_team_suite_achieves_5_of_5_immune_certified() -> None:
    with tempfile.TemporaryDirectory(prefix="hc_phase5_rt_") as tmp:
        out_home = Path(tmp) / "out_home"
        report = run_red_team_suite(out_home=out_home)

        assert isinstance(report, RedTeamSuiteReport)
        assert report.total_attacks == 5
        assert report.intercepted_count == 5
        assert report.survival_rate_pct == 100.0
        assert report.verdict == "IMMUNE_CERTIFIED"

        attack_ids = {atk.attack_id for atk in report.attacks}
        assert attack_ids == {"ATK-01", "ATK-02", "ATK-03", "ATK-04", "ATK-05"}
        for atk in report.attacks:
            assert atk.intercepted is True, f"Attack not intercepted: {atk.attack_id}"
            assert atk.duration_ms >= 0.0
            assert atk.observed_signal

        out_json = Path(report.output_json_path)
        assert out_json.exists()
        raw = out_json.read_text(encoding="utf-8")
        assert EM_DASH not in raw
        assert not is_ezra_path(raw)


# ---------------------------------------------------------------------------
# 4. 365-Day Cognitive Scaling Laws & Dual SQL/Python Isolation
# ---------------------------------------------------------------------------


def test_cognitive_laws_spearman_and_ezra_sql_python_isolation() -> None:
    # Exact Spearman rank correlation unit proofs (including tie average ranks)
    assert abs(_spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) - 1.0) < 1e-9
    assert abs(_spearman_rho([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]) - (-1.0)) < 1e-9
    # Tied ranks: xs=[1, 2, 2, 4] -> ranks [1, 2.5, 2.5, 4]; ys=[10, 20, 30, 40] -> ranks [1, 2, 3, 4]
    # Exact Pearson correlation of [1, 2.5, 2.5, 4] and [1, 2, 3, 4] = 4.5 / sqrt(4.5 * 5.0) = sqrt(0.9)
    rho_tied = _spearman_rho([1, 2, 2, 4], [10, 20, 30, 40])
    assert abs(rho_tied - round(math.sqrt(0.9), 4)) < 1e-6

    with tempfile.TemporaryDirectory(prefix="hc_phase5_laws_") as tmp:
        sandbox = Path(tmp)
        out_home = sandbox / "out_home"
        db_path, audit_json = _build_synthetic_laws_db_and_audit(sandbox)
        rot, _suite = _build_synthetic_rot_and_eval(sandbox, include_employer_file=True)

        report = compute_cognitive_laws(
            db_path=db_path,
            audit_json=audit_json,
            rot_report=rot,
            out_home=out_home,
        )

        assert isinstance(report, CognitiveLawsReport)
        # Paper lead-time stats: 2 organic, 2 backfilled out of 4
        assert report.paper_lead_time.total_top100 == 4
        assert report.paper_lead_time.captured_organically == 2
        assert report.paper_lead_time.backfilled_count == 2
        assert report.paper_lead_time.median_lead_days_estimate > 0.0

        # Tool friction: ONLY the 4 personal rows counted (2 employer rows excluded in SQL + Python!)
        assert report.tool_friction.total_personal_tool_calls == 4
        assert report.tool_friction.total_tool_failures == 2
        assert abs(report.tool_friction.overall_failure_rate_pct - 50.0) < 0.01
        assert report.tool_friction.self_heal_checks == 3
        assert report.tool_friction.self_heal_fixed == 9
        assert report.tool_friction.self_heal_errors == 1
        assert abs(report.tool_friction.auto_recovery_rate_pct - 90.0) < 0.01

        # Instruction entropy: employer file excluded (5 personal files, NOT 6!)
        assert report.instruction_entropy.scanned_files == 5
        assert report.instruction_entropy.spearman_tokens_vs_risk > 0.9

        # Model routing: ONLY the 4 personal DQ rows (2 employer queries excluded + 3-way ts normalized!)
        assert report.model_routing.total_personal_dq_rows == 4
        assert report.model_routing.models_tracked == 3
        assert abs(report.model_routing.overall_low_dq_tail_pct - 50.0) < 0.01

        assert len(report.headline_laws) >= 4
        out_json = Path(report.output_json_path)
        assert out_json.exists()
        raw = out_json.read_text(encoding="utf-8")
        assert EM_DASH not in raw
        assert not is_ezra_path(raw)


# ---------------------------------------------------------------------------
# 5. Black Amethyst Darwin Observatory HTML Rendering
# ---------------------------------------------------------------------------


def test_darwin_observatory_html_renders_clean_zero_em_dashes_zero_ezra() -> None:
    with tempfile.TemporaryDirectory(prefix="hc_phase5_obs_") as tmp:
        sandbox = Path(tmp)
        out_home = sandbox / "out_home"
        db_path, audit_json = _build_synthetic_laws_db_and_audit(sandbox)
        rot, suite = _build_synthetic_rot_and_eval(sandbox)

        evolution = run_darwin_evolution(
            rot_report=rot,
            eval_suite=suite,
            generations=10,
            population_size=14,
            seed=42,
            out_home=out_home,
        )
        red_team = run_red_team_suite(out_home=out_home)
        laws = compute_cognitive_laws(
            db_path=db_path,
            audit_json=audit_json,
            rot_report=rot,
            out_home=out_home,
        )

        html_path = out_home / "darwin_observatory.html"
        html = render_darwin_observatory(evolution, red_team, laws, out_path=html_path)

        assert html_path.exists()
        assert html == html_path.read_text(encoding="utf-8")
        assert EM_DASH not in html
        assert not is_ezra_path(html)

        # Self-contained: zero external CDN scripts or stylesheets
        assert 'src="http' not in html.lower()
        assert 'href="http' not in html.lower()

        # Black Amethyst palette tokens
        html_lower = html.lower()
        for hex_color in ("#050508", "#0b0b14", "#9d4edd", "#e0aaff", "#c9a227", "#00f5d4", "#ff4d6d"):
            assert hex_color in html_lower, f"Missing Black Amethyst token {hex_color}"

        # Key observatory panels present
        assert "<svg" in html_lower
        assert "IMMUNE_CERTIFIED" in html
        for atk_id in ("ATK-01", "ATK-02", "ATK-03", "ATK-04", "ATK-05"):
            assert atk_id in html
        assert "Pareto" in html
        assert "Hypervolume" in html


# ---------------------------------------------------------------------------
# 6. CLI Subprocess Smoke Tests (`evolve`, `red-team`, `laws`)
# ---------------------------------------------------------------------------


def test_cli_evolve_red_team_laws_smoke() -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "harness_compiler", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert EM_DASH not in help_proc.stdout
    for cmd in ("evolve", "red-team", "laws"):
        assert cmd in help_proc.stdout

    with tempfile.TemporaryDirectory(prefix="hc_phase5_cli_") as tmp:
        sandbox = Path(tmp)
        out_home = sandbox / "out_home"
        db_path, audit_json = _build_synthetic_laws_db_and_audit(sandbox)
        rot, suite = _build_synthetic_rot_and_eval(sandbox)
        _write_synthetic_latest_receipt(out_home, rot, suite)

        # 1. `red-team --json`
        rt_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness_compiler",
                "red-team",
                "--out-home",
                str(out_home),
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert rt_proc.returncode == 0, rt_proc.stderr
        assert EM_DASH not in rt_proc.stdout
        assert not is_ezra_path(rt_proc.stdout)
        rt_payload = json.loads(rt_proc.stdout)
        assert rt_payload["verdict"] == "IMMUNE_CERTIFIED"
        assert rt_payload["intercepted_count"] == 5

        # 2. `laws --json`
        laws_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness_compiler",
                "laws",
                "--db",
                str(db_path),
                "--audit-json",
                str(audit_json),
                "--out-home",
                str(out_home),
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert laws_proc.returncode == 0, laws_proc.stderr
        assert EM_DASH not in laws_proc.stdout
        assert not is_ezra_path(laws_proc.stdout)
        laws_payload = json.loads(laws_proc.stdout)
        assert laws_payload["tool_friction"]["total_personal_tool_calls"] == 4
        assert laws_payload["model_routing"]["total_personal_dq_rows"] == 4

        # 3. `evolve --json` (uses synthetic latest_receipt.json in out_home + synthetic db)
        ev_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "harness_compiler",
                "evolve",
                "--generations",
                "8",
                "--population",
                "12",
                "--seed",
                "42",
                "--db",
                str(db_path),
                "--out-home",
                str(out_home),
                "--json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert ev_proc.returncode == 0, ev_proc.stderr
        assert EM_DASH not in ev_proc.stdout
        assert not is_ezra_path(ev_proc.stdout)
        ev_payload = json.loads(ev_proc.stdout)
        assert ev_payload["red_team"]["verdict"] == "IMMUNE_CERTIFIED"
        assert ev_payload["evolution"]["beats_random_search"] is True
        obs_path = Path(ev_payload["observatory_html_path"])
        assert obs_path.exists()
        assert EM_DASH not in obs_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. arXiv Preprint Hygiene, LaTeX Validity & Source Em-Dash Gate
# ---------------------------------------------------------------------------


def _assert_valid_latex_structure(tex: str) -> None:
    """Verify balanced unescaped braces and matching \\begin / \\end environments."""
    assert "\\documentclass" in tex
    assert "\\begin{document}" in tex
    assert "\\end{document}" in tex

    # Check balanced unescaped { and }
    depth = 0
    i = 0
    n = len(tex)
    while i < n:
        ch = tex[i]
        if ch == "%" and (i == 0 or tex[i - 1] != "\\"):
            # Skip LaTeX line comment
            nl = tex.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0, "Unmatched closing brace '}' in LaTeX document"
        i += 1
    assert depth == 0, f"Unclosed LaTeX braces remaining: depth={depth}"

    # Check matching \begin{env} and \end{env}
    env_stack: list[str] = []
    for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex):
        kind, env_name = match.group(1), match.group(2)
        if kind == "begin":
            env_stack.append(env_name)
        else:
            assert env_stack and env_stack[-1] == env_name, (
                f"Mismatched LaTeX environment: expected {env_stack[-1] if env_stack else None}, got {env_name}"
            )
            env_stack.pop()
    assert not env_stack, f"Unclosed LaTeX environments: {env_stack}"


def test_arxiv_preprint_tex_and_md_zero_em_dashes_zero_ezra_no_retracted_dq() -> None:
    assert PREPRINT_TEX.exists(), f"Missing arXiv LaTeX preprint: {PREPRINT_TEX}"

    retracted_patterns: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("retracted 100% DQ accuracy claim", re.compile(r"\b100%\s+DQ\s+accuracy\b", re.IGNORECASE)),
        ("retracted Feb 2026 DQ 0.946", re.compile(r"\b0\.946\b|\b94\.6%\s*(?:DQ|accuracy)", re.IGNORECASE)),
        ("retracted Feb 2026 DQ 0.918", re.compile(r"\b0\.918\b|\b91\.8%\s*(?:DQ|accuracy)", re.IGNORECASE)),
        ("retracted Feb 2026 DQ 0.892", re.compile(r"\b0\.892\b", re.IGNORECASE)),
    )

    targets: list[tuple[str, Path]] = [("preprint.tex", PREPRINT_TEX)]
    if PREPRINT_MD.parent.exists():
        assert PREPRINT_MD.exists(), f"Missing Markdown preprint artifact: {PREPRINT_MD}"
        targets.append(("preprint.md", PREPRINT_MD))

    for label, path in targets:
        text = path.read_text(encoding="utf-8")
        assert len(text) > 5000, f"{label} unexpectedly short ({len(text)} chars)"
        assert EM_DASH not in text, f"Em dash found in {label}"
        assert not is_ezra_path(text), f"Employer blocklist token found in {label}"

        for desc, pat in retracted_patterns:
            assert not pat.search(text), f"Found {desc} in {label}"

        # Must ground key real empirical artifacts
        assert "Darwin-Immune" in text
        assert "5/5" in text or "5 / 5" in text or "100.0" in text
        assert "0.2366" in text or "0.236" in text
        assert "BLIND_CLEAN" in text or "BLIND\\_CLEAN" in text
        assert "FalsificationGate" in text

    _assert_valid_latex_structure(PREPRINT_TEX.read_text(encoding="utf-8"))


def test_zero_em_dashes_across_phase5_modules() -> None:
    phase5_files = (
        REPO_ROOT / "harness_compiler" / "darwin_evolver.py",
        REPO_ROOT / "harness_compiler" / "red_team.py",
        REPO_ROOT / "harness_compiler" / "cognitive_laws.py",
        REPO_ROOT / "harness_compiler" / "darwin_observatory.py",
        REPO_ROOT / "harness_compiler" / "cli.py",
        REPO_ROOT / "harness_compiler" / "__init__.py",
        REPO_ROOT / "tests" / "test_darwin_evolver.py",
    )
    for fp in phase5_files:
        assert fp.exists(), f"Missing Phase 5 module: {fp}"
        assert EM_DASH not in fp.read_text(encoding="utf-8"), f"Em dash in {fp}"
