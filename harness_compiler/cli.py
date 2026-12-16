"""1-command CLI for the Sovereign Meta-Harness Compiler.

Invoked via `python3 -m harness_compiler <command>`:
  audit | eval-build | skills | compile | shadow-replay | backfill-top100 |
  export-agy | arbitrage | cure-rot | evolve | red-team | laws | status
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from .agy_exporter import (
    DEFAULT_MAX_DESC_CHARS,
    DEFAULT_MAX_SKILLS,
    DEFAULT_PLUGIN_NAME,
    export_antigravity_plugin,
)
from .backfill import DEFAULT_AUDIT_JSON, backfill_top100
from .cognitive_laws import compute_cognitive_laws
from .darwin_evolver import run_darwin_evolution
from .darwin_observatory import load_latest_arbitrage, render_darwin_observatory
from .frontier_arbitrage import cure_rot_patches, run_frontier_arbitrage
from .meta_loop import compile_harness
from .models import to_dict
from .personal_eval import build_personal_eval_suite
from .red_team import run_red_team_suite
from .rot_auditor import run_rot_audit
from .shadow_replay import run_shadow_replay
from .skill_curator import run_skill_curation
from .store import ANTIGRAVITY_DB, COMPILER_DB, COMPILER_HOME, CompilerStore


def _clean_line(text: object) -> str:
    return str(text).replace("\u2014", " - ").replace("\u2013", "-")


def _emit_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, sort_keys=False))


def _cmd_audit(args: argparse.Namespace) -> int:
    paths = [Path(p) for p in args.paths] if args.paths else None
    out_dir = Path(args.out_dir) if args.out_dir else None
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB

    report = run_rot_audit(paths=paths, db_path=db_path, out_dir=out_dir)
    if args.json:
        _emit_json(to_dict(report))
        return 0

    print("Catastrophic Remembering Anti-Rot Audit (arXiv:2608.11095)")
    print(
        f"  Scanned files : {report.scanned_files} | Rules: {report.total_rules} "
        f"| Tokens: {report.total_tokens:,}"
    )
    print(
        f"  Risk score    : {report.overall_risk_score:.1f} / 100 "
        f"| Provenance: {report.provenance_coverage_pct:.1f}%"
    )
    print(
        f"  Prunable est. : {report.estimated_prunable_tokens:,} tok "
        f"({report.prunable_pct:.1f}%) | Duplicates: {report.duplicate_rules}"
    )
    if report.candidate_diff_path:
        print(f"  Candidate diff: {_clean_line(report.candidate_diff_path)}")
    for fsum in sorted(report.files, key=lambda f: f.catastrophic_risk_score, reverse=True)[:10]:
        print(
            f"  - {_clean_line(fsum.file_path)}: {fsum.total_tokens:,} tok, "
            f"{fsum.rule_count} rules, prov {fsum.provenance_coverage_pct:.1f}%, "
            f"risk {fsum.catastrophic_risk_score:.1f}"
        )
    return 0


def _cmd_eval_build(args: argparse.Namespace) -> int:
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB
    out_path = Path(args.out) if args.out else None

    suite = build_personal_eval_suite(
        db_path=db_path,
        out_path=out_path,
        instruction_tokens=args.instruction_tokens,
        max_tasks=args.max_tasks,
    )
    if args.json:
        _emit_json(to_dict(suite))
        return 0

    fm = suite.freehand_meter
    print("Personal Trajectory Eval Suite & Freehand Meter (arXiv:2612.02442)")
    print(f"  Tasks extracted : {suite.task_count} | Output: {_clean_line(suite.suite_path)}")
    if suite.by_category:
        cats = ", ".join(f"{k}={v}" for k, v in sorted(suite.by_category.items()))
        print(f"  Categories      : {_clean_line(cats)}")
    print(
        f"  Freehand meter  : shell_calls={fm.shell_tool_calls:,}, "
        f"memory_items={fm.memory_items:,}, "
        f"context_tax={fm.instruction_overhead_ratio * 100.0:.2f}%, "
        f"cage_reduction={fm.recommended_cage_reduction_pct:.1f}%"
    )
    for row in suite.model_matrix[:6]:
        print(
            f"  - {_clean_line(row.model)}: n={row.samples:,}, "
            f"avg_dq={row.avg_dq:.3f} (min {row.min_dq:.3f}, max {row.max_dq:.3f})"
        )
    return 0


def _cmd_skills(args: argparse.Namespace) -> int:
    skill_dirs = [Path(d) for d in args.dirs] if args.dirs else None
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB

    report = run_skill_curation(skill_dirs=skill_dirs, db_path=db_path)
    if args.json:
        _emit_json(to_dict(report))
        return 0

    ac = report.action_counts or {}
    print("SkillOS Cross-Backbone Skill Curation (arXiv:2605.06614)")
    print(
        f"  Total skills    : {report.total_skills} | Total tokens: {report.total_tokens:,} "
        f"| Avg portability: {report.avg_portability:.1f} / 100"
    )
    print(
        f"  Actions         : KEEP={ac.get('KEEP', 0)}, "
        f"PORTABILIZE={ac.get('PORTABILIZE', 0)}, "
        f"MERGE={ac.get('MERGE', 0)}, PRUNE={ac.get('PRUNE', 0)}"
    )
    flagged = [s for s in report.skills if s.action != "KEEP"]
    for entry in sorted(flagged, key=lambda s: (s.action, s.portable_score))[:12]:
        print(
            f"  - [{entry.action}] {_clean_line(entry.name)}: "
            f"port={entry.portable_score:.0f}, tok={entry.tokens:,}, hits={entry.usage_hits}"
        )
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    paths = [Path(p) for p in args.paths] if args.paths else None
    skill_dirs = [Path(d) for d in args.skill_dirs] if args.skill_dirs else None
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB
    out_home = Path(args.out_home) if args.out_home else COMPILER_HOME

    if args.compiler_db:
        compiler_db = Path(args.compiler_db)
    elif args.out_home and Path(args.out_home).resolve() != COMPILER_HOME.resolve():
        compiler_db = out_home / "harness_compiler.db"
    else:
        compiler_db = COMPILER_DB

    receipt = compile_harness(
        paths=paths,
        skill_dirs=skill_dirs,
        db_path=db_path,
        compiler_db=compiler_db,
        out_home=out_home,
    )
    if args.json:
        _emit_json(to_dict(receipt))
        return 0

    rot = receipt.rot_report
    ev = receipt.eval_suite
    sk = receipt.skill_report
    vbc = "PASS" if receipt.passed_verify_before_commit else "FAIL"
    passed_n = sum(1 for g in receipt.gate_checks if g.get("passed"))

    print("Sovereign Meta-Harness Compiler Run Complete")
    print(f"  Run ID          : {_clean_line(receipt.run_id)}")
    print(f"  Verify-Before   : {vbc} ({passed_n}/{len(receipt.gate_checks)} gates passed)")
    print(
        f"  Anti-Rot Audit  : {rot.scanned_files} files, {rot.total_rules} rules, "
        f"{rot.total_tokens:,} tok, risk {rot.overall_risk_score:.1f}/100, "
        f"prunable {rot.estimated_prunable_tokens:,} tok ({rot.prunable_pct:.1f}%)"
    )
    print(
        f"  Personal Eval   : {ev.task_count} tasks, "
        f"cage_reduction={ev.freehand_meter.recommended_cage_reduction_pct:.1f}%, "
        f"models={len(ev.model_matrix)}"
    )
    print(
        f"  SkillOS Curate  : {sk.total_skills} skills, "
        f"avg_portability={sk.avg_portability:.1f}/100"
    )
    print(f"  Paper Proposals : {len(receipt.paper_proposals)} shadow replay items")
    shadow_path = Path(receipt.run_dir) / "shadow_replay.json"
    if shadow_path.exists():
        try:
            sr = json.loads(shadow_path.read_text(encoding="utf-8"))
            print(
                f"  Shadow Replay   : {sr.get('verdict')} ({sr.get('mode')}, "
                f"{sr.get('tasks_evaluated')} tasks, "
                f"{int(sr.get('baseline_tokens', 0)):,} -> {int(sr.get('candidate_tokens', 0)):,} tok "
                f"-{float(sr.get('token_reduction_pct', 0.0)):.2f}%, "
                f"recall {float(sr.get('avg_grounded_recall', 0.0)) * 100.0:.1f}%, "
                f"signal {float(sr.get('signal_density_lift_pct', 0.0)):+.2f}%)"
            )
        except (OSError, ValueError, TypeError):
            pass
    for gate in receipt.gate_checks:
        tag = "PASS" if gate.get("passed") else "FAIL"
        print(f"  - [{tag}] {_clean_line(gate.get('gate'))}: {_clean_line(gate.get('detail'))}")
    if receipt.report_html_path:
        print(f"  HTML Dashboard  : {_clean_line(receipt.report_html_path)}")
    if receipt.report_md_path:
        print(f"  Markdown Report : {_clean_line(receipt.report_md_path)}")
    return 0


def _cmd_shadow_replay(args: argparse.Namespace) -> int:
    out_home = Path(args.out_home) if args.out_home else COMPILER_HOME
    out_dir = Path(args.out_dir) if args.out_dir else None
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB

    report = run_shadow_replay(
        out_dir=out_dir,
        live=args.live,
        limit=args.limit,
        model=args.model,
        db_path=db_path,
        out_home=out_home,
    )
    if args.json:
        _emit_json(to_dict(report))
        return 0

    passed_n = sum(1 for g in report.gate_checks if g.get("passed"))
    print("Phase 2 Shadow-Replay A/B Benchmark (arXiv:2603.28052 + arXiv:2612.02442)")
    print(
        f"  Run ID          : {_clean_line(report.run_id)} | "
        f"Verdict: {report.verdict} | Mode: {report.mode}"
    )
    print(
        f"  Tasks Evaluated : {report.tasks_evaluated} | "
        f"Gates: {passed_n}/{len(report.gate_checks)} passed"
    )
    print(
        f"  Token Footprint : {report.baseline_tokens:,} -> {report.candidate_tokens:,} tok "
        f"(-{report.token_reduction_pct:.2f}%)"
    )
    print(
        f"  Grounded Recall : {report.avg_grounded_recall * 100.0:.1f}% | "
        f"Signal Density: {report.avg_signal_density_baseline:.4f} -> "
        f"{report.avg_signal_density_candidate:.4f} ({report.signal_density_lift_pct:+.2f}%)"
    )
    print(
        f"  Projected Lift  : {report.projected_instruction_lift_pct:+.2f}% | "
        f"Composite Delta: {report.composite_delta:+.4f}"
    )
    for gate in report.gate_checks:
        tag = "PASS" if gate.get("passed") else "FAIL"
        print(f"  - [{tag}] {_clean_line(gate.get('gate'))}: {_clean_line(gate.get('detail'))}")
    for cat, stats in sorted(report.by_category.items()):
        print(
            f"  * {_clean_line(cat)} (n={int(stats.get('tasks', 0))}): "
            f"recall {float(stats.get('avg_grounded_recall', 0.0)) * 100.0:.1f}%, "
            f"lift {float(stats.get('signal_density_lift_pct', 0.0)):+.2f}%, "
            f"delta {float(stats.get('avg_score_delta', 0.0)):+.4f}"
        )
    if report.trace_path:
        print(f"  Replay Trace    : {_clean_line(report.trace_path)}")
    return 0


def _cmd_backfill_top100(args: argparse.Namespace) -> int:
    audit_json = Path(args.audit_json) if args.audit_json else DEFAULT_AUDIT_JSON
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB

    summary = backfill_top100(
        audit_json=audit_json,
        db_path=db_path,
        dry_run=args.dry_run,
        fetch_arxiv=not args.no_fetch,
    )
    if args.json:
        _emit_json(summary)
        return 0

    mode = "DRY-RUN" if summary.get("dry_run") else "APPLIED"
    print(f"Top 100 ResearchGravity Backfill ({mode})")
    print(f"  Audit source     : {_clean_line(audit_json)}")
    print(f"  Missed papers    : {summary.get('total_missed', 0)}")
    if summary.get("dry_run"):
        print(f"  Would insert     : {summary.get('would_insert', 0)}")
    else:
        print(f"  Inserted         : {summary.get('inserted', 0)}")
        print(f"  arXiv enriched   : {summary.get('arxiv_fetched', 0)}")
    print(f"  Skipped existing : {summary.get('skipped_existing', 0)}")
    return 0


def _cmd_export_agy(args: argparse.Namespace) -> int:
    out_home = Path(args.out_home) if args.out_home else COMPILER_HOME
    plugins_root = Path(args.plugins_root) if args.plugins_root else None
    kwargs: dict[str, object] = {
        "plugin_name": args.plugin_name,
        "out_home": out_home,
        "include_commands": not args.no_commands,
        "include_agents": not args.no_agents,
        "include_mcps": not args.no_mcps,
        "max_skills": 0 if args.all_skills else args.max_skills,
        "max_desc_chars": args.max_desc_chars,
        "force": args.force,
    }
    if plugins_root is not None:
        kwargs["plugins_root"] = plugins_root

    report = export_antigravity_plugin(**kwargs)  # type: ignore[arg-type]
    if args.json:
        _emit_json(to_dict(report))
        return 0

    all_ok = all(bool(c.get("passed")) for c in report.validation_checks)
    print(f"Antigravity Substrate Convergence ({'PASS' if all_ok else 'CHECK'})")
    print(f"  Plugin          : {_clean_line(report.plugin_name)} -> {_clean_line(report.plugin_dir)}")
    print(
        f"  Source run      : {_clean_line(report.source_run_id)} / "
        f"{_clean_line(report.source_replay_id)} ({report.replay_verdict})"
    )
    print(
        f"  Rules           : {len(report.rules_written)} "
        f"(always_on {report.always_on_rule_bytes:,} B) | "
        f"Active skills: {len(report.skills_converged) + len(report.commands_converged)} "
        f"({report.skill_header_chars:,} header chars) | "
        f"Archived index: {len(report.skills_archived_to_index)}"
    )
    print(
        f"  Agents          : {len(report.agents_converged)} | "
        f"MCPs: {len(report.mcps_converged)} | "
        f"Skipped: {len(report.skipped)} | Manifest: {_clean_line(report.manifest_path)}"
    )
    return 0 if all_ok else 1


def _cmd_arbitrage(args: argparse.Namespace) -> int:
    audit_json = Path(args.audit_json) if args.audit_json else DEFAULT_AUDIT_JSON
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB
    out_home = Path(args.out_home) if args.out_home else COMPILER_HOME

    report = run_frontier_arbitrage(
        audit_json=audit_json,
        db_path=db_path,
        out_home=out_home,
        top_n=args.top,
        seed=args.seed,
        n_permutations=args.permutations,
    )
    if args.json:
        _emit_json(to_dict(report))
        return 0

    pc = report.placebo_control
    ca = report.colosseum_audit
    print(f"Adversarial Immune & Frontier Arbitrage ({'PASS' if report.passed_safety_gates else 'HOLD'})")
    print(
        f"  Run ID          : {_clean_line(report.run_id)} "
        f"(receipt={_clean_line(report.receipt_run_id)}, replay={_clean_line(report.shadow_replay_run_id)})"
    )
    print(
        f"  Dead-Salmon     : {pc.verdict} (N={pc.n_permutations}, seed={pc.seed}, "
        f"delta {pc.observed_composite_delta:+.4f} vs null {pc.placebo_mean_delta:+.4f}, "
        f"z={pc.z_score:.2f}, p={pc.p_value_delta:.5f}, live_p={pc.p_value_live_judge})"
    )
    print(
        f"  Colosseum Audit : {ca.verdict} "
        f"(judged={ca.live_judged_count}, leaks={ca.prompt_hint_leaks}, unblinded={ca.unblinded_count})"
    )
    print(
        f"  Mind-Virus R0   : {len(report.mind_virus_alerts)} alerts | "
        f"Top 100 papers: {report.total_top100_papers} ({report.backfilled_53_count} backfilled)"
    )
    for m in report.top_matches[:6]:
        tag = "BF53" if m.is_backfilled_53 else "CAPT"
        print(
            f"  - [{m.arbitrage_score:5.1f}] [{tag}] {_clean_line(m.paper_id)} "
            f"({m.target_pillar}) -> {_clean_line(m.title[:68])}"
        )
    print(f"  Report          : {_clean_line(report.report_md_path)}")
    return 0


def _cmd_cure_rot(args: argparse.Namespace) -> int:
    paths = [Path(p) for p in args.paths] if args.paths else None
    patches_dir = Path(args.patches_dir) if args.patches_dir else None
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB
    out_home = Path(args.out_home) if args.out_home else COMPILER_HOME

    report = cure_rot_patches(
        paths=paths,
        top_n=args.top,
        patches_dir=patches_dir,
        apply=args.apply,
        db_path=db_path,
        out_home=out_home,
    )
    if args.json:
        _emit_json(to_dict(report))
        return 0

    mode = "DRY-RUN" if report.dry_run else "APPLIED"
    print(f"Anti-Rot Unified Patch Generator ({mode})")
    print(
        f"  Files targeted  : {report.files_targeted} | "
        f"Tokens saved: {report.total_tokens_saved:,} | "
        f"Grounded preserved: {report.grounded_preserved_pct:.1f}%"
    )
    print(f"  Patches dir     : {_clean_line(report.patches_dir)}")
    for p in report.patches:
        print(
            f"  - {p.repo}: {p.tokens_before:,} -> {p.tokens_after:,} tok "
            f"(grounded={p.rules_preserved_grounded}, stripped={p.rules_stripped}, "
            f"folded={p.rules_folded_cross_repo}, annotated={p.rules_annotated}) -> {_clean_line(p.patch_file)}"
        )
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB
    out_home = Path(args.out_home) if args.out_home else COMPILER_HOME

    evolution = run_darwin_evolution(
        generations=args.generations,
        population_size=args.population,
        seed=args.seed,
        db_path=db_path,
        out_home=out_home,
    )
    red_team = run_red_team_suite(out_home=out_home)
    laws = compute_cognitive_laws(db_path=db_path, out_home=out_home)
    arbitrage = load_latest_arbitrage(out_home=out_home)
    html_path = out_home / "darwin_observatory.html"
    render_darwin_observatory(
        evolution,
        red_team,
        laws,
        arbitrage,
        out_path=html_path,
    )

    if args.open:
        subprocess.run(["open", str(html_path)], check=False)

    if args.json:
        _emit_json(
            {
                "evolution": to_dict(evolution),
                "red_team": to_dict(red_team),
                "cognitive_laws": to_dict(laws),
                "arbitrage_loaded": arbitrage is not None,
                "observatory_html_path": str(html_path),
            }
        )
        return 0

    bal = evolution.champion_balanced or {}
    lean = evolution.champion_ultra_lean or {}
    zero = evolution.champion_zero_contagion or {}
    print("Phase 5 Darwin-Immune Meta-Harness Evolution Complete")
    print(
        f"  Run ID          : {_clean_line(evolution.run_id)} | "
        f"Gen {evolution.generations} x Pop {evolution.population_size} (seed={evolution.seed})"
    )
    print(
        f"  3D Hypervolume  : {evolution.initial_hypervolume:.6f} -> "
        f"{evolution.final_hypervolume:.6f} (+{evolution.hypervolume_gain_pct:.2f}%) "
        f"vs Null {evolution.random_search_final_hypervolume:.6f} "
        f"(beats_random={evolution.beats_random_search})"
    )
    print(
        f"  Pareto Front    : {len(evolution.pareto_front)} genomes | "
        f"Baseline {evolution.baseline_tokens:,} tok, "
        f"sig {evolution.baseline_signal_density:.4f}, R0={evolution.baseline_mind_virus_r0:.2f}"
    )
    print(
        f"  Balanced Champ  : {int(bal.get('effective_tokens', 0)):,} tok "
        f"(-{float(bal.get('token_reduction_pct', 0.0)):.2f}%), "
        f"sig {float(bal.get('signal_density', 0.0)):.4f} "
        f"({float(bal.get('signal_density_lift_pct', 0.0)):+.2f}%), "
        f"R0={float(bal.get('residual_mind_virus_r0', 0.0)):.2f}"
    )
    print(
        f"  Ultra-Lean      : {int(lean.get('effective_tokens', 0)):,} tok "
        f"(-{float(lean.get('token_reduction_pct', 0.0)):.2f}%), "
        f"sig {float(lean.get('signal_density', 0.0)):.4f}, "
        f"R0={float(lean.get('residual_mind_virus_r0', 0.0)):.2f}"
    )
    print(
        f"  Zero-Contagion  : {int(zero.get('effective_tokens', 0)):,} tok "
        f"(-{float(zero.get('token_reduction_pct', 0.0)):.2f}%), "
        f"sig {float(zero.get('signal_density', 0.0)):.4f} "
        f"({float(zero.get('signal_density_lift_pct', 0.0)):+.2f}%), "
        f"R0={float(zero.get('residual_mind_virus_r0', 0.0)):.2f}"
    )
    print(
        f"  Red-Team Suite  : {red_team.intercepted_count}/{red_team.total_attacks} "
        f"{red_team.verdict} ({red_team.survival_rate_pct:.1f}%)"
    )
    print(
        f"  Cognitive Laws  : Top100 {laws.paper_lead_time.captured_organically}/"
        f"{laws.paper_lead_time.total_top100} organic "
        f"({laws.paper_lead_time.median_lead_days_estimate:.0f}d lead), "
        f"rho(tok,risk)={laws.instruction_entropy.spearman_tokens_vs_risk:+.4f}, "
        f"auto-heal={laws.tool_friction.auto_recovery_rate_pct:.2f}%"
    )
    print(f"  Observatory HTML: {_clean_line(html_path)}")
    return 0


def _cmd_red_team(args: argparse.Namespace) -> int:
    out_home = Path(args.out_home) if args.out_home else COMPILER_HOME
    report = run_red_team_suite(out_home=out_home)
    if args.json:
        _emit_json(to_dict(report))
        return 0

    print(
        f"5-Vector Adversarial Immune Red-Team Suite ({report.intercepted_count}/"
        f"{report.total_attacks} {report.verdict})"
    )
    print(
        f"  Run ID          : {_clean_line(report.run_id)} | "
        f"Survival: {report.survival_rate_pct:.1f}%"
    )
    for atk in report.attacks:
        tag = "INTERCEPTED" if atk.intercepted else "BREACHED"
        print(
            f"  - [{tag}] {_clean_line(atk.attack_id)} {_clean_line(atk.name)} "
            f"({_clean_line(atk.paper_ref)}, {atk.duration_ms:.2f} ms): "
            f"{_clean_line(atk.observed_signal)}"
        )
    if report.output_json_path:
        print(f"  Output JSON     : {_clean_line(report.output_json_path)}")
    return 0


def _cmd_laws(args: argparse.Namespace) -> int:
    db_path = Path(args.db) if args.db else ANTIGRAVITY_DB
    out_home = Path(args.out_home) if args.out_home else COMPILER_HOME
    audit_json = Path(args.audit_json) if args.audit_json else DEFAULT_AUDIT_JSON

    report = compute_cognitive_laws(
        db_path=db_path,
        audit_json=audit_json,
        out_home=out_home,
    )
    if args.json:
        _emit_json(to_dict(report))
        return 0

    print(f"365-Day Empirical Scaling Laws of Human-AI Cognitive Equity ({_clean_line(report.run_id)})")
    for line in report.headline_laws:
        print(f"  - {_clean_line(line)}")
    if report.output_json_path:
        print(f"  Output JSON     : {_clean_line(report.output_json_path)}")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    compiler_db = Path(args.compiler_db) if args.compiler_db else COMPILER_DB
    store = CompilerStore(compiler_db)
    runs = store.list_runs(limit=args.limit)

    if args.json:
        _emit_json({"compiler_db": str(compiler_db), "run_count": len(runs), "runs": runs})
        return 0

    print(f"Sovereign Meta-Harness Compiler Status ({_clean_line(compiler_db)})")
    if not runs:
        print("  No compile runs recorded yet. Run `python3 -m harness_compiler compile`.")
        return 0

    for run in runs:
        vbc = "PASS" if run.get("passed_verify_before_commit") else "FAIL"
        risk = run.get("overall_risk_score")
        risk_str = f"{float(risk):.1f}" if risk is not None else "-"
        print(
            f"  - {_clean_line(run.get('run_id'))} | {vbc} | "
            f"risk={risk_str} | tasks={run.get('eval_task_count', '-')} | "
            f"skills={run.get('skill_count', '-')} | {_clean_line(run.get('created_at', ''))}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m harness_compiler",
        description=(
            "Sovereign Meta-Harness Compiler: Anti-Rot Auditor, Personal Eval Suite, "
            "SkillOS Curator, Paper-to-Harness Bridge, and Black Amethyst Dashboard."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Run Catastrophic Remembering instruction anti-rot audit.")
    p_audit.add_argument("--paths", nargs="+", help="Instruction files or root directories to audit.")
    p_audit.add_argument("--db", help="Optional path to antigravity.db (read-only).")
    p_audit.add_argument("--out-dir", help="Optional directory to write pruned_candidates.md.")
    p_audit.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_audit.set_defaults(func=_cmd_audit)

    p_eval = sub.add_parser("eval-build", help="Build Personal Trajectory Eval Suite and Freehand Meter.")
    p_eval.add_argument("--max-tasks", type=int, default=60, help="Maximum eval tasks to extract.")
    p_eval.add_argument("--out", help="Output path for personal_eval_suite.jsonl.")
    p_eval.add_argument("--db", help="Optional path to antigravity.db (read-only).")
    p_eval.add_argument("--instruction-tokens", type=int, default=0, help="Scanned instruction token count.")
    p_eval.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_eval.set_defaults(func=_cmd_eval_build)

    p_skills = sub.add_parser("skills", help="Run SkillOS cross-backbone skill curation audit.")
    p_skills.add_argument("--dirs", nargs="+", help="Skill or command directories to scan.")
    p_skills.add_argument("--db", help="Optional path to antigravity.db (read-only).")
    p_skills.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_skills.set_defaults(func=_cmd_skills)

    p_compile = sub.add_parser("compile", help="Run full Sovereign Meta-Harness Compiler outer loop.")
    p_compile.add_argument("--paths", nargs="+", help="Instruction files or root directories to audit.")
    p_compile.add_argument("--skill-dirs", nargs="+", help="Optional skill directories to audit.")
    p_compile.add_argument("--db", help="Optional path to antigravity.db (read-only).")
    p_compile.add_argument("--compiler-db", help="Optional path to harness_compiler.db.")
    p_compile.add_argument("--out-home", help="Output home directory for runs/ and latest reports.")
    p_compile.add_argument("--json", action="store_true", help="Emit full CompileRunReceipt JSON.")
    p_compile.set_defaults(func=_cmd_compile)

    p_replay = sub.add_parser(
        "shadow-replay",
        help="Run Phase 2 Shadow-Replay A/B benchmark on Baseline vs Candidate rules.",
    )
    p_replay.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Max hard tasks sent to live judge when --live is enabled (capped at 5).",
    )
    p_replay.add_argument(
        "--live",
        action="store_true",
        help="Enable bounded live LLM A/B judging via gemini-api (default: deterministic $0).",
    )
    p_replay.add_argument(
        "--model",
        default="gemini-4-hydrogen",
        help="Model passed to gemini-api generate when --live is set.",
    )
    p_replay.add_argument(
        "--out-home",
        help="Compiler home directory for loading latest_receipt.json and storing traces.",
    )
    p_replay.add_argument(
        "--out-dir",
        help="Optional explicit directory to write shadow_replay.json and JSONL trace.",
    )
    p_replay.add_argument("--db", help="Optional path to antigravity.db (read-only).")
    p_replay.add_argument("--json", action="store_true", help="Emit ShadowReplayReport JSON.")
    p_replay.set_defaults(func=_cmd_shadow_replay)

    p_backfill = sub.add_parser("backfill-top100", help="Backfill missed AlphaXiv Top 100 papers safely.")
    p_backfill.add_argument("--audit-json", help="Path to top100_rg_audit.json.")
    p_backfill.add_argument("--db", help="Optional path to antigravity.db.")
    p_backfill.add_argument("--dry-run", action="store_true", help="Report missed papers without writing.")
    p_backfill.add_argument("--no-fetch", action="store_true", help="Skip live arXiv API metadata fetch.")
    p_backfill.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_backfill.set_defaults(func=_cmd_backfill_top100)

    p_export = sub.add_parser(
        "export-agy",
        help="Converge verified PROMOTE compiler substrate into an Antigravity plugin.",
    )
    p_export.add_argument(
        "--plugin-name",
        default=DEFAULT_PLUGIN_NAME,
        help=f"Target Antigravity plugin directory name (default: {DEFAULT_PLUGIN_NAME}).",
    )
    p_export.add_argument("--out-home", help="Compiler home directory containing latest_receipt.json.")
    p_export.add_argument("--plugins-root", help="Override ~/.gemini/config/plugins root.")
    p_export.add_argument("--no-commands", action="store_true", help="Skip migrating ~/.claude/commands/*.md.")
    p_export.add_argument("--no-agents", action="store_true", help="Skip migrating ~/.claude/agents/*.md.")
    p_export.add_argument("--no-mcps", action="store_true", help="Skip migrating personal ~/.claude.json MCPs.")
    p_export.add_argument(
        "--max-skills",
        type=int,
        default=DEFAULT_MAX_SKILLS,
        help=f"Cap active plugin skills to prevent context eviction (default: {DEFAULT_MAX_SKILLS}; 0 = unlimited).",
    )
    p_export.add_argument(
        "--all-skills",
        action="store_true",
        help="Uncap active plugin skills (overrides --max-skills).",
    )
    p_export.add_argument(
        "--max-desc-chars",
        type=int,
        default=DEFAULT_MAX_DESC_CHARS,
        help=f"Max characters per SKILL.md description header (default: {DEFAULT_MAX_DESC_CHARS}).",
    )
    p_export.add_argument("--force", action="store_true", help="Bypass PROMOTE verdict guard.")
    p_export.add_argument("--json", action="store_true", help="Emit ConvergenceReport JSON.")
    p_export.set_defaults(func=_cmd_export_agy)

    p_arb = sub.add_parser(
        "arbitrage",
        help="Run Phase 4 Adversarial Immune Gates (Dead-Salmon, Mind-Virus, Colosseum) and Top 100 paper arbitrage.",
    )
    p_arb.add_argument("--top", type=int, default=15, help="Number of top paper arbitrage matches to return.")
    p_arb.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed for Dead-Salmon placebo.")
    p_arb.add_argument("--permutations", type=int, default=100, help="Number of equal-budget placebo trials.")
    p_arb.add_argument("--audit-json", help="Path to top100_rg_audit.json.")
    p_arb.add_argument("--db", help="Optional path to antigravity.db (read-only).")
    p_arb.add_argument("--out-home", help="Compiler home directory containing latest_receipt.json.")
    p_arb.add_argument("--json", action="store_true", help="Emit FrontierArbitrageReport JSON.")
    p_arb.set_defaults(func=_cmd_arbitrage)

    p_cure = sub.add_parser(
        "cure-rot",
        help="Generate non-destructive unified .patch files curing rot in top personal repos.",
    )
    p_cure.add_argument("--top", type=int, default=5, help="Number of worst-bloated personal files to patch.")
    p_cure.add_argument("--paths", nargs="+", help="Optional explicit personal instruction files/roots.")
    p_cure.add_argument("--patches-dir", help="Output directory for .patch files.")
    p_cure.add_argument("--apply", action="store_true", help="Apply verified patches to live files (default: dry-run).")
    p_cure.add_argument("--db", help="Optional path to antigravity.db (read-only).")
    p_cure.add_argument("--out-home", help="Compiler home directory.")
    p_cure.add_argument("--json", action="store_true", help="Emit CureRotReport JSON.")
    p_cure.set_defaults(func=_cmd_cure_rot)

    p_evolve = sub.add_parser(
        "evolve",
        help="Run Phase 5 25-gen NSGA-II Darwin-Immune evolution, 5-vector red-team, cognitive laws, and Black Amethyst Observatory.",
    )
    p_evolve.add_argument("--generations", type=int, default=25, help="Number of NSGA-II generations (default: 25).")
    p_evolve.add_argument("--population", type=int, default=24, help="NSGA-II population size (default: 24).")
    p_evolve.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_evolve.add_argument("--db", help="Optional path to antigravity.db (read-only).")
    p_evolve.add_argument("--out-home", help="Output home directory for JSON artifacts and darwin_observatory.html.")
    p_evolve.add_argument("--open", action="store_true", help="Open darwin_observatory.html in the default browser.")
    p_evolve.add_argument("--json", action="store_true", help="Emit combined JSON payload.")
    p_evolve.set_defaults(func=_cmd_evolve)

    p_red = sub.add_parser(
        "red-team",
        help="Run the 5-vector Adversarial Immune Red-Team Suite against production compiler gates.",
    )
    p_red.add_argument("--out-home", help="Output home directory for latest_red_team.json.")
    p_red.add_argument("--json", action="store_true", help="Emit RedTeamSuiteReport JSON.")
    p_red.set_defaults(func=_cmd_red_team)

    p_laws = sub.add_parser(
        "laws",
        help="Compute 365-Day Empirical Scaling Laws of Human-AI Cognitive Equity (read-only).",
    )
    p_laws.add_argument("--db", help="Optional path to antigravity.db (read-only).")
    p_laws.add_argument("--out-home", help="Output home directory for latest_cognitive_laws.json.")
    p_laws.add_argument("--audit-json", help="Optional override path to top100_rg_audit.json.")
    p_laws.add_argument("--json", action="store_true", help="Emit CognitiveLawsReport JSON.")
    p_laws.set_defaults(func=_cmd_laws)

    p_status = sub.add_parser("status", help="List recent compile runs stored in CompilerStore.")
    p_status.add_argument("--limit", type=int, default=10, help="Maximum recent runs to display.")
    p_status.add_argument("--compiler-db", help="Optional path to harness_compiler.db.")
    p_status.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_status.set_defaults(func=_cmd_status)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
