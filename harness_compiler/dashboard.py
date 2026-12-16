"""Black Amethyst HTML dashboard and Markdown report renderers.

Renders CompileRunReceipt artifacts strictly in Dico Angelo's personal /
Metaventions AI Black Amethyst visual identity (Void Obsidian #050508,
smoked glass #10111B, Royal Amethyst #A855F7, Optical Cyan #38BDF8).
Zero em dashes are emitted anywhere in rendered Markdown or HTML.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

from .models import (
    CompileRunReceipt,
    FileRotSummary,
    ModelRoutingStats,
    PaperBridgeProposal,
    SkillAuditEntry,
)
from .shadow_replay import ShadowReplayReport

EM_DASH = "\u2014"
EN_DASH = "\u2013"

PILLAR_META: dict[str, tuple[str, str]] = {
    "META_HARNESS_LOOP": ("Meta-Harness Loop", "pillar-amethyst"),
    "ANTI_ROT_PROVENANCE": ("Anti-Rot Provenance", "pillar-rose"),
    "SKILLOS_CURATION": ("SkillOS Curation", "pillar-cyan"),
    "FREEHAND_RUNTIME": ("Freehand Runtime", "pillar-emerald"),
}

ACTION_META: dict[str, tuple[str, str]] = {
    "KEEP": ("KEEP", "badge-emerald"),
    "PORTABILIZE": ("PORTABILIZE", "badge-amber"),
    "MERGE": ("MERGE", "badge-cyan"),
    "PRUNE": ("PRUNE", "badge-rose"),
}

VERDICT_META: dict[str, tuple[str, str]] = {
    "PROMOTE": ("PROMOTE", "badge-emerald"),
    "HOLD": ("HOLD", "badge-amber"),
    "REJECT": ("REJECT", "badge-rose"),
}


def _clean_text(value: object) -> str:
    """Convert any value to a safe string with zero em or en dashes."""
    text = "" if value is None else str(value)
    if EM_DASH in text:
        text = text.replace(EM_DASH, " - ")
    if EN_DASH in text:
        text = text.replace(EN_DASH, "-")
    return re.sub(r" {2,}", " ", text)


def _esc(value: object) -> str:
    """Clean em dashes and HTML-escape dynamic content."""
    return html.escape(_clean_text(value), quote=True)


def _short_path(path_str: str) -> str:
    """Compact home prefix to '~/' for scannable display."""
    cleaned = _clean_text(path_str)
    home = str(Path.home())
    if cleaned.startswith(home):
        return "~" + cleaned[len(home) :]
    return cleaned


def _risk_tone(score: float) -> str:
    if score >= 65.0:
        return "tone-rose"
    if score >= 35.0:
        return "tone-amber"
    return "tone-emerald"


def _portability_tone(score: float) -> str:
    if score >= 80.0:
        return "tone-emerald"
    if score >= 60.0:
        return "tone-amber"
    return "tone-rose"


def _dq_tone(score: float) -> str:
    if score >= 0.80:
        return "tone-emerald"
    if score >= 0.65:
        return "tone-cyan"
    return "tone-amber"


def _clamp_pct(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


def _md_cell(value: object) -> str:
    """Escape pipe characters and newlines for Markdown table cells."""
    return _clean_text(value).replace("|", "\\|").replace("\n", " ").strip()


def _render_shadow_replay_markdown(shadow_replay: ShadowReplayReport) -> list[str]:
    """Render Phase 2 Shadow-Replay A/B Scorecard Markdown lines."""
    recall_pct = shadow_replay.avg_grounded_recall * 100.0
    passed_gates = sum(1 for g in shadow_replay.gate_checks if g.get("passed"))
    total_gates = len(shadow_replay.gate_checks)

    lines: list[str] = [
        "",
        "## Phase 2: Shadow-Replay A/B Scorecard (`arXiv:2603.28052` + `arXiv:2612.02442`)",
        "",
        (
            f"- **Verdict:** **{shadow_replay.verdict}** | "
            f"**Mode:** `{_clean_text(shadow_replay.mode)}` | "
            f"**Tasks Evaluated:** `{shadow_replay.tasks_evaluated}` | "
            f"**Replay Gates:** `{passed_gates}/{total_gates}` passed"
        ),
        f"- **Replay Run ID:** `{_clean_text(shadow_replay.run_id)}`",
    ]
    if shadow_replay.trace_path:
        lines.append(f"- **Replay Trace:** `{_short_path(shadow_replay.trace_path)}`")

    lines.extend(
        [
            "",
            "| A/B Metric | Baseline | Candidate | Delta / Lift |",
            "| --- | ---: | ---: | ---: |",
            (
                f"| Instruction Tokens | {shadow_replay.baseline_tokens:,} "
                f"| {shadow_replay.candidate_tokens:,} "
                f"| -{shadow_replay.token_reduction_pct:.2f}% |"
            ),
            (
                f"| Avg Grounded Recall | 100.0% "
                f"| {recall_pct:.1f}% "
                f"| {recall_pct - 100.0:+.1f}% |"
            ),
            (
                f"| Signal Density (rules / 1K tok) | {shadow_replay.avg_signal_density_baseline:.4f} "
                f"| {shadow_replay.avg_signal_density_candidate:.4f} "
                f"| {shadow_replay.signal_density_lift_pct:+.2f}% |"
            ),
            (
                f"| Projected Instruction Lift | 0.00% "
                f"| {shadow_replay.projected_instruction_lift_pct:+.2f}% "
                f"| composite {shadow_replay.composite_delta:+.4f} |"
            ),
        ]
    )

    if shadow_replay.gate_checks:
        lines.extend(
            [
                "",
                "| Replay Gate | Status | Metric | Detail |",
                "| --- | --- | ---: | --- |",
            ]
        )
        for gate in shadow_replay.gate_checks:
            status_txt = "PASS" if gate.get("passed") else "FAIL"
            lines.append(
                f"| `{_md_cell(gate.get('gate', 'unknown'))}` | **{status_txt}** "
                f"| `{_md_cell(gate.get('metric', '-'))}` | {_md_cell(gate.get('detail', ''))} |"
            )

    if shadow_replay.by_category:
        lines.extend(
            [
                "",
                "| Eval Category | Tasks | Grounded Recall | Base Density | Cand Density | Density Lift | Avg Delta |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cat, stats in sorted(shadow_replay.by_category.items()):
            lines.append(
                f"| `{_md_cell(cat)}` "
                f"| {int(stats.get('tasks', 0))} "
                f"| {float(stats.get('avg_grounded_recall', 0.0)) * 100.0:.1f}% "
                f"| {float(stats.get('avg_signal_density_baseline', 0.0)):.4f} "
                f"| {float(stats.get('avg_signal_density_candidate', 0.0)):.4f} "
                f"| {float(stats.get('signal_density_lift_pct', 0.0)):+.2f}% "
                f"| {float(stats.get('avg_score_delta', 0.0)):+.4f} |"
            )

    if shadow_replay.top_improved_tasks:
        lines.extend(
            [
                "",
                "| Top Improved Task | Category | Difficulty | Recall | Score Delta | Summary |",
                "| --- | --- | --- | ---: | ---: | --- |",
            ]
        )
        for item in shadow_replay.top_improved_tasks[:5]:
            lines.append(
                f"| `{_md_cell(item.get('task_id', ''))}` "
                f"| `{_md_cell(item.get('category', ''))}` "
                f"| {_md_cell(item.get('difficulty', ''))} "
                f"| {float(item.get('grounded_recall', 0.0)) * 100.0:.1f}% "
                f"| {float(item.get('score_delta', 0.0)):+.4f} "
                f"| {_md_cell(item.get('prompt_summary', ''))} |"
            )

    return lines


def render_markdown_report(
    receipt: CompileRunReceipt,
    shadow_replay: ShadowReplayReport | None = None,
) -> str:
    """Render a concise, structured Markdown report for a compile run."""
    rot = receipt.rot_report
    ev = receipt.eval_suite
    fm = ev.freehand_meter
    sk = receipt.skill_report
    proposals = receipt.paper_proposals

    gate_status = "PASS" if receipt.passed_verify_before_commit else "FAIL"
    passed_count = sum(1 for g in receipt.gate_checks if g.get("passed"))
    total_gates = len(receipt.gate_checks)
    context_tax_pct = fm.instruction_overhead_ratio * 100.0
    heal_rate = (
        (fm.auto_fix_count / fm.self_heal_checks * 100.0)
        if fm.self_heal_checks > 0
        else 0.0
    )

    lines: list[str] = [
        "# Sovereign Meta-Harness Compiler Report",
        "",
        f"- **Run ID:** `{_clean_text(receipt.run_id)}`",
        f"- **Generated At:** `{_clean_text(receipt.created_at)}`",
        f"- **Verify-Before-Commit (`arXiv:2601.05918`):** **{gate_status}** ({passed_count}/{total_gates} gates passed)",
        "- **4-Paper Convergence Stack:** Meta-Harness (`arXiv:2603.28052`), Catastrophic Remembering (`arXiv:2608.11095`), SkillOS (`arXiv:2605.06614`), Freehand (`arXiv:2612.02442`)",
        f"- **Trace Directory:** `{_short_path(receipt.run_dir)}`",
        "",
        "## 1. Verify-Before-Commit Gates (`arXiv:2601.05918`)",
        "",
        "| Gate | Status | Metric | Detail |",
        "| --- | --- | ---: | --- |",
    ]

    for gate in receipt.gate_checks:
        status_txt = "PASS" if gate.get("passed") else "FAIL"
        lines.append(
            f"| `{_md_cell(gate.get('gate', 'unknown'))}` | **{status_txt}** "
            f"| `{_md_cell(gate.get('metric', '-'))}` | {_md_cell(gate.get('detail', ''))} |"
        )

    if shadow_replay is not None:
        lines.extend(_render_shadow_replay_markdown(shadow_replay))

    lines.extend(
        [
            "",
            "## 2. Freehand Harness Meter (`arXiv:2612.02442`)",
            "",
            "| Signal | Value | Reference |",
            "| --- | ---: | --- |",
            f"| Shell Tool Calls | {fm.shell_tool_calls:,} | Bash / Read / Edit / Write / Grep / Glob |",
            f"| Local Memory Items | {fm.memory_items:,} | Papers + Findings + Sessions |",
            f"| Instruction Tokens | {fm.instruction_tokens:,} | Scanned CLAUDE.md / AGENTS.md |",
            f"| 128K Context Tax | {context_tax_pct:.2f}% | Fraction consumed before user prompt |",
            f"| Self-Heal Auto-Fixes | {fm.auto_fix_count:,} / {fm.self_heal_checks:,} | {heal_rate:.1f}% auto-remediation rate |",
            f"| Recommended Cage Reduction | {fm.recommended_cage_reduction_pct:.1f}% | Target <= 3,000 lean instruction tokens |",
            "",
            "## 3. Catastrophic Remembering Anti-Rot Audit (`arXiv:2608.11095`)",
            "",
            f"- **Overall Risk Score:** `{rot.overall_risk_score:.1f} / 100`",
            f"- **Scanned Files:** `{rot.scanned_files}` | **Total Rules:** `{rot.total_rules}` | **Total Tokens:** `{rot.total_tokens:,}`",
            f"- **Provenance Coverage:** `{rot.provenance_coverage_pct:.1f}%`",
            f"- **Estimated Prunable Tokens:** `{rot.estimated_prunable_tokens:,}` (`{rot.prunable_pct:.1f}%`) | **Duplicate Rules:** `{rot.duplicate_rules}`",
        ]
    )

    if rot.candidate_diff_path:
        lines.append(
            f"- **Candidate Diff (Non-Destructive):** `{_short_path(rot.candidate_diff_path)}`"
        )

    if rot.files:
        lines.extend(
            [
                "",
                "| Instruction File | Lines | Tokens | Rules | Provenance | Bloat Tokens | Dupes | Stale | Risk |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        sorted_files = sorted(
            rot.files, key=lambda f: f.catastrophic_risk_score, reverse=True
        )
        for fsum in sorted_files:
            lines.append(
                f"| `{_md_cell(_short_path(fsum.file_path))}` "
                f"| {fsum.total_lines:,} "
                f"| {fsum.total_tokens:,} "
                f"| {fsum.rule_count} "
                f"| {fsum.provenance_coverage_pct:.1f}% "
                f"| {fsum.bloat_tokens:,} "
                f"| {fsum.duplicate_count} "
                f"| {fsum.stale_count} "
                f"| {fsum.catastrophic_risk_score:.1f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Personal Trajectory Eval Suite & Empirical DQ Matrix",
            "",
            f"- **Total Eval Tasks:** `{ev.task_count}`",
            f"- **Suite JSONL:** `{_short_path(ev.suite_path)}`",
        ]
    )

    if ev.by_category:
        cat_summary = ", ".join(
            f"`{_clean_text(cat)}`: {count}"
            for cat, count in sorted(ev.by_category.items())
        )
        lines.append(f"- **Stratification:** {cat_summary}")

    if ev.model_matrix:
        lines.extend(
            [
                "",
                "| Model | Samples | Avg DQ | Min DQ | Max DQ |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in ev.model_matrix:
            lines.append(
                f"| `{_md_cell(row.model)}` | {row.samples:,} "
                f"| {row.avg_dq:.3f} | {row.min_dq:.3f} | {row.max_dq:.3f} |"
            )
    else:
        lines.append("- *No empirical model DQ rows available in this database.*")

    action_counts = sk.action_counts or {}
    lines.extend(
        [
            "",
            "## 5. SkillOS Cross-Backbone Skill Curation (`arXiv:2605.06614`)",
            "",
            f"- **Total Skills:** `{sk.total_skills}` | **Total Tokens:** `{sk.total_tokens:,}` | **Avg Portability:** `{sk.avg_portability:.1f} / 100`",
            (
                "- **Action Distribution:** "
                f"`KEEP`: {action_counts.get('KEEP', 0)}, "
                f"`PORTABILIZE`: {action_counts.get('PORTABILIZE', 0)}, "
                f"`MERGE`: {action_counts.get('MERGE', 0)}, "
                f"`PRUNE`: {action_counts.get('PRUNE', 0)}"
            ),
        ]
    )

    actionable_skills = [s for s in sk.skills if s.action != "KEEP"]
    if actionable_skills:
        lines.extend(
            [
                "",
                "| Skill | Action | Portability | Tokens | Usage | Vendor Signals | Overlaps |",
                "| --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for entry in sorted(actionable_skills, key=lambda s: (s.action, s.portable_score)):
            signals = ", ".join(entry.vendor_lock_signals[:4]) or "-"
            overlaps = ", ".join(entry.overlap_with[:3]) or "-"
            lines.append(
                f"| `{_md_cell(entry.name)}` | **{entry.action}** "
                f"| {entry.portable_score:.1f} | {entry.tokens:,} "
                f"| {entry.usage_hits} | {_md_cell(signals)} | {_md_cell(overlaps)} |"
            )

    lines.extend(
        [
            "",
            "## 6. Paper-to-Harness Shadow Replay Queue (`arXiv:2603.28052`)",
            "",
        ]
    )

    if proposals:
        lines.extend(
            [
                "| arXiv ID | Paper | Target Pillar | Eval Slice | Expected Gain |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for prop in proposals:
            lines.append(
                f"| `{_md_cell(prop.paper_id)}` | {_md_cell(prop.title)} "
                f"| `{_md_cell(prop.target_pillar)}` | `{_md_cell(prop.eval_slice_category)}` "
                f"| {_md_cell(prop.expected_gain)} |"
            )
        lines.append("")
        for idx, prop in enumerate(proposals, start=1):
            lines.extend(
                [
                    f"### {idx}. `{_clean_text(prop.paper_id)}` - {_clean_text(prop.title)}",
                    f"- **Target Pillar:** `{_clean_text(prop.target_pillar)}` | **Relevance:** `{prop.relevance}/5` | **Eval Slice:** `{_clean_text(prop.eval_slice_category)}`",
                    f"- **Hypothesis:** {_clean_text(prop.hypothesis)}",
                    f"- **Mutation Diff Outline:** {_clean_text(prop.mutation_diff_outline)}",
                    f"- **Expected Gain:** {_clean_text(prop.expected_gain)}",
                    "",
                ]
            )
    else:
        lines.append("- *No paper bridge proposals generated.*")

    lines.extend(
        [
            "---",
            "",
            "*Sovereign Meta-Harness Compiler - Personal / Metaventions AI Black Amethyst Telemetry*",
            "",
        ]
    )

    return _clean_text("\n".join(lines))


def _render_file_rows_html(files: list[FileRotSummary]) -> str:
    if not files:
        return (
            '<tr><td colspan="9" class="empty-cell">'
            "No instruction files discovered for this run."
            "</td></tr>"
        )

    rows: list[str] = []
    for fsum in sorted(files, key=lambda f: f.catastrophic_risk_score, reverse=True):
        tone = _risk_tone(fsum.catastrophic_risk_score)
        risk_w = _clamp_pct(fsum.catastrophic_risk_score)
        prov_w = _clamp_pct(fsum.provenance_coverage_pct)
        rows.append(
            "<tr>"
            f'<td class="mono path-cell" title="{_esc(fsum.file_path)}">{_esc(_short_path(fsum.file_path))}</td>'
            f'<td class="num">{fsum.total_lines:,}</td>'
            f'<td class="num">{fsum.total_tokens:,}</td>'
            f'<td class="num">{fsum.rule_count}</td>'
            '<td class="bar-cell">'
            f'<div class="mini-metric"><span>{fsum.provenance_coverage_pct:.1f}%</span>'
            f'<div class="bar-track"><div class="bar-fill tone-cyan" style="width:{prov_w:.1f}%"></div></div></div>'
            "</td>"
            f'<td class="num">{fsum.bloat_tokens:,}</td>'
            f'<td class="num">{fsum.duplicate_count}</td>'
            f'<td class="num">{fsum.stale_count}</td>'
            '<td class="bar-cell">'
            f'<div class="mini-metric"><span class="risk-val {tone}">{fsum.catastrophic_risk_score:.1f}</span>'
            f'<div class="bar-track"><div class="bar-fill {tone}" style="width:{risk_w:.1f}%"></div></div></div>'
            "</td>"
            "</tr>"
        )
    return "\n".join(rows)


def _render_model_rows_html(matrix: list[ModelRoutingStats]) -> str:
    if not matrix:
        return (
            '<tr><td colspan="5" class="empty-cell">'
            "No empirical DQ score telemetry found in antigravity.db."
            "</td></tr>"
        )

    rows: list[str] = []
    for row in matrix:
        tone = _dq_tone(row.avg_dq)
        pct = _clamp_pct(row.avg_dq * 100.0)
        rows.append(
            "<tr>"
            f'<td class="mono">{_esc(row.model)}</td>'
            f'<td class="num">{row.samples:,}</td>'
            '<td class="bar-cell">'
            f'<div class="mini-metric"><span class="mono">{row.avg_dq:.3f}</span>'
            f'<div class="bar-track"><div class="bar-fill {tone}" style="width:{pct:.1f}%"></div></div></div>'
            "</td>"
            f'<td class="num mono muted">{row.min_dq:.3f}</td>'
            f'<td class="num mono">{row.max_dq:.3f}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _render_eval_categories_html(by_category: dict[str, int], total_tasks: int) -> str:
    if not by_category:
        return '<div class="empty-note">No eval tasks extracted in this run.</div>'

    palette = {
        "error_recovery": ("Error Recovery", "tone-rose"),
        "low_dq_reasoning": ("Low-DQ Reasoning", "tone-amber"),
        "session_completion": ("Session Completion", "tone-amethyst"),
        "golden_anchor": ("Golden Anchor", "tone-emerald"),
    }
    denom = max(1, total_tasks)
    blocks: list[str] = []
    for cat, count in sorted(by_category.items(), key=lambda kv: (-kv[1], kv[0])):
        label, tone = palette.get(cat, (cat.replace("_", " ").title(), "tone-cyan"))
        pct = _clamp_pct((count / denom) * 100.0)
        blocks.append(
            '<div class="cat-row">'
            f'<div class="cat-head"><span>{_esc(label)}</span>'
            f'<span class="mono">{count} ({pct:.0f}%)</span></div>'
            f'<div class="bar-track tall"><div class="bar-fill {tone}" style="width:{pct:.1f}%"></div></div>'
            "</div>"
        )
    return "\n".join(blocks)


def _render_skill_rows_html(skills: list[SkillAuditEntry]) -> str:
    if not skills:
        return (
            '<tr><td colspan="7" class="empty-cell">'
            "No skills discovered in configured skill directories."
            "</td></tr>"
        )

    order = {"PRUNE": 0, "MERGE": 1, "PORTABILIZE": 2, "KEEP": 3}
    ordered = sorted(
        skills,
        key=lambda s: (order.get(s.action, 9), s.portable_score, -s.tokens, s.name),
    )

    rows: list[str] = []
    for entry in ordered:
        action_label, action_cls = ACTION_META.get(entry.action, (entry.action, "badge-cyan"))
        tone = _portability_tone(entry.portable_score)
        pct = _clamp_pct(entry.portable_score)
        signals = ", ".join(entry.vendor_lock_signals[:3]) if entry.vendor_lock_signals else "Portable"
        overlaps = ", ".join(entry.overlap_with[:2]) if entry.overlap_with else "-"
        rows.append(
            "<tr>"
            f'<td class="mono" title="{_esc(entry.path)}">{_esc(entry.name)}</td>'
            f'<td><span class="pill {action_cls}">{_esc(action_label)}</span></td>'
            '<td class="bar-cell">'
            f'<div class="mini-metric"><span class="mono">{entry.portable_score:.0f}</span>'
            f'<div class="bar-track"><div class="bar-fill {tone}" style="width:{pct:.1f}%"></div></div></div>'
            "</td>"
            f'<td class="num">{entry.tokens:,}</td>'
            f'<td class="num">{entry.usage_hits}</td>'
            f'<td class="muted small-cell">{_esc(signals)}</td>'
            f'<td class="mono muted small-cell">{_esc(overlaps)}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _render_paper_cards_html(proposals: list[PaperBridgeProposal]) -> str:
    if not proposals:
        return '<div class="empty-note">No Paper-to-Harness shadow proposals queued.</div>'

    cards: list[str] = []
    for idx, prop in enumerate(proposals, start=1):
        pillar_label, pillar_cls = PILLAR_META.get(
            prop.target_pillar, (prop.target_pillar, "pillar-amethyst")
        )
        cards.append(
            '<article class="paper-card">'
            '<div class="paper-top">'
            f'<span class="arxiv-chip mono">#{idx:02d} arXiv:{_esc(prop.paper_id)}</span>'
            '<div class="paper-tags">'
            f'<span class="pill {pillar_cls}">{_esc(pillar_label)}</span>'
            f'<span class="pill badge-slate mono">{_esc(prop.eval_slice_category)}</span>'
            f'<span class="pill badge-amethyst mono">REL {prop.relevance}/5</span>'
            "</div>"
            "</div>"
            f'<h3 class="paper-title">{_esc(prop.title)}</h3>'
            f'<p class="paper-field"><span class="field-k">Hypothesis:</span> {_esc(prop.hypothesis)}</p>'
            f'<p class="paper-field"><span class="field-k">Mutation Diff:</span> <span class="mono">{_esc(prop.mutation_diff_outline)}</span></p>'
            f'<p class="paper-field gain"><span class="field-k">Expected Gain:</span> {_esc(prop.expected_gain)}</p>'
            "</article>"
        )
    return "\n".join(cards)


def _render_gate_cards_html(gate_checks: list[dict]) -> str:
    if not gate_checks:
        return '<div class="empty-note">No Verify-Before-Commit gates evaluated.</div>'

    cards: list[str] = []
    for gate in gate_checks:
        passed = bool(gate.get("passed"))
        cls = "gate-pass" if passed else "gate-fail"
        badge = "PASS" if passed else "BLOCK"
        badge_cls = "badge-emerald" if passed else "badge-rose"
        cards.append(
            f'<div class="gate-card {cls}">'
            '<div class="gate-head">'
            f'<span class="mono gate-name">{_esc(gate.get("gate", "unknown"))}</span>'
            f'<span class="pill {badge_cls}">{badge}</span>'
            "</div>"
            f'<div class="gate-metric mono">Metric: {_esc(gate.get("metric", "-"))}</div>'
            f'<p class="gate-detail">{_esc(gate.get("detail", ""))}</p>'
            "</div>"
        )
    return "\n".join(cards)


def _render_shadow_replay_html(shadow_replay: ShadowReplayReport | None) -> str:
    """Render the Phase 2 Shadow-Replay A/B Scorecard smoked-glass section."""
    if shadow_replay is None:
        return ""

    verdict_label, verdict_cls = VERDICT_META.get(
        shadow_replay.verdict, (shadow_replay.verdict, "badge-amber")
    )
    mode_label = (
        "LIVE HYBRID JUDGE"
        if shadow_replay.mode == "live_hybrid"
        else "DETERMINISTIC ($0)"
    )
    recall_pct = shadow_replay.avg_grounded_recall * 100.0
    recall_tone = "tone-emerald" if shadow_replay.avg_grounded_recall >= 1.0 else "tone-rose"
    lift_tone = "tone-cyan" if shadow_replay.signal_density_lift_pct > 0.0 else "tone-amber"
    delta_tone = "tone-emerald" if shadow_replay.composite_delta > 0.0 else "tone-rose"
    cand_ratio = (
        _clamp_pct((shadow_replay.candidate_tokens / float(shadow_replay.baseline_tokens)) * 100.0)
        if shadow_replay.baseline_tokens > 0
        else 100.0
    )

    gate_pills: list[str] = []
    for gate in shadow_replay.gate_checks:
        g_pass = bool(gate.get("passed"))
        g_cls = "badge-emerald" if g_pass else "badge-rose"
        g_tag = "PASS" if g_pass else "FAIL"
        gate_pills.append(
            f'<span class="pill {g_cls} mono" title="{_esc(gate.get("detail", ""))}">'
            f'{g_tag}: {_esc(gate.get("gate", "unknown"))}</span>'
        )

    cat_rows: list[str] = []
    for cat, stats in sorted(shadow_replay.by_category.items()):
        c_recall = float(stats.get("avg_grounded_recall", 0.0)) * 100.0
        c_base = float(stats.get("avg_signal_density_baseline", 0.0))
        c_cand = float(stats.get("avg_signal_density_candidate", 0.0))
        c_lift = float(stats.get("signal_density_lift_pct", 0.0))
        c_delta = float(stats.get("avg_score_delta", 0.0))
        c_tone = "tone-emerald" if c_recall >= 100.0 else "tone-rose"
        lift_bar_w = _clamp_pct(abs(c_lift) * 2.5)
        cat_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(cat)}</td>'
            f'<td class="num">{int(stats.get("tasks", 0))}</td>'
            f'<td class="num"><span class="risk-val {c_tone} mono">{c_recall:.1f}%</span></td>'
            f'<td class="num mono muted">{c_base:.4f}</td>'
            f'<td class="num mono">{c_cand:.4f}</td>'
            '<td class="bar-cell">'
            f'<div class="mini-metric"><span class="mono">{c_lift:+.2f}%</span>'
            f'<div class="bar-track"><div class="bar-fill {lift_tone}" style="width:{lift_bar_w:.1f}%"></div></div></div>'
            "</td>"
            f'<td class="num mono">{c_delta:+.4f}</td>'
            "</tr>"
        )

    cat_tbody = (
        "\n".join(cat_rows)
        if cat_rows
        else '<tr><td colspan="7" class="empty-cell">No category replay metrics available.</td></tr>'
    )

    top_rows: list[str] = []
    for item in shadow_replay.top_improved_tasks[:5]:
        judge_winner = item.get("live_judge_winner")
        judge_txt = f" [judge:{judge_winner}]" if judge_winner else ""
        top_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(item.get("task_id", ""))}</td>'
            f'<td><span class="pill badge-slate mono">{_esc(item.get("category", ""))}</span></td>'
            f'<td class="mono muted">{_esc(item.get("difficulty", ""))}</td>'
            f'<td class="num mono">{float(item.get("grounded_recall", 0.0)) * 100.0:.1f}%</td>'
            f'<td class="num mono">{float(item.get("score_delta", 0.0)):+.4f}</td>'
            f'<td class="small-cell muted">{_esc(str(item.get("prompt_summary", "")) + judge_txt)}</td>'
            "</tr>"
        )

    top_section = ""
    if top_rows:
        top_section = (
            '<div style="margin-top:16px">'
            '<div class="kpi-label" style="margin-bottom:8px">Top Improved Personal Eval Tasks</div>'
            '<div class="table-wrap">'
            "<table>"
            "<thead><tr>"
            "<th>Task ID</th><th>Category</th><th>Difficulty</th>"
            '<th class="num">Recall</th><th class="num">Score Delta</th><th>Prompt Summary</th>'
            "</tr></thead>"
            f'<tbody>{"".join(top_rows)}</tbody>'
            "</table>"
            "</div>"
            "</div>"
        )

    return f"""
    <section class="glass section">
      <div class="section-head">
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">
          <h2 class="section-title">Phase 2 Shadow-Replay A/B Scorecard</h2>
          <span class="pill {verdict_cls} mono">VERDICT: {_esc(verdict_label)}</span>
          <span class="pill badge-amethyst mono">{_esc(mode_label)}</span>
        </div>
        <span class="section-ref mono">arXiv:2603.28052 + arXiv:2612.02442 // {shadow_replay.tasks_evaluated} Tasks Evaluated</span>
      </div>

      <div class="meter-grid">
        <div class="meter-stat">
          <div class="meter-k">Baseline vs Candidate Tokens</div>
          <div class="meter-v mono">{shadow_replay.candidate_tokens:,} <span class="muted" style="font-size:13px">/ {shadow_replay.baseline_tokens:,}</span></div>
          <div class="meter-sub">-{shadow_replay.token_reduction_pct:.2f}% context tax reduction</div>
        </div>
        <div class="meter-stat">
          <div class="meter-k">Grounded Rule Recall</div>
          <div class="meter-v mono risk-val {recall_tone}">{recall_pct:.1f}%</div>
          <div class="meter-sub">Zero dropped ACTIVE_GROUNDED rules gate</div>
        </div>
        <div class="meter-stat">
          <div class="meter-k">Signal Density Lift</div>
          <div class="meter-v mono risk-val {lift_tone}">{shadow_replay.signal_density_lift_pct:+.2f}%</div>
          <div class="meter-sub">{shadow_replay.avg_signal_density_baseline:.4f} -&gt; {shadow_replay.avg_signal_density_candidate:.4f} rules/1K tok</div>
        </div>
        <div class="meter-stat">
          <div class="meter-k">Projected Lift / Delta</div>
          <div class="meter-v mono risk-val {delta_tone}">{shadow_replay.projected_instruction_lift_pct:+.2f}%</div>
          <div class="meter-sub">Composite A/B delta: {shadow_replay.composite_delta:+.4f}</div>
        </div>
      </div>

      <div class="gauge-block">
        <div class="gauge-label-row">
          <span>Candidate Instruction Footprint vs Baseline (100%)</span>
          <span class="mono">{shadow_replay.candidate_tokens:,} / {shadow_replay.baseline_tokens:,} tok ({cand_ratio:.1f}%)</span>
        </div>
        <div class="bar-track tall">
          <div class="bar-fill tone-cyan" style="width:{cand_ratio:.1f}%"></div>
        </div>
      </div>

      <div class="action-strip">
        {" ".join(gate_pills)}
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Eval Category</th>
              <th class="num">Tasks</th>
              <th class="num">Grounded Recall</th>
              <th class="num">Base Density</th>
              <th class="num">Cand Density</th>
              <th>Signal Lift</th>
              <th class="num">Avg Delta</th>
            </tr>
          </thead>
          <tbody>
            {cat_tbody}
          </tbody>
        </table>
      </div>
      {top_section}
    </section>
"""


def render_html_dashboard(
    receipt: CompileRunReceipt,
    shadow_replay: ShadowReplayReport | None = None,
) -> str:
    """Render a self-contained single-file Black Amethyst HTML dashboard."""
    rot = receipt.rot_report
    ev = receipt.eval_suite
    fm = ev.freehand_meter
    sk = receipt.skill_report
    proposals = receipt.paper_proposals

    passed_gates = sum(1 for g in receipt.gate_checks if g.get("passed"))
    total_gates = len(receipt.gate_checks)
    vbc_cls = "status-pass" if receipt.passed_verify_before_commit else "status-fail"
    vbc_label = (
        f"VERIFY-BEFORE-COMMIT PASS ({passed_gates}/{total_gates})"
        if receipt.passed_verify_before_commit
        else f"VERIFY-BEFORE-COMMIT BLOCKED ({passed_gates}/{total_gates})"
    )

    context_tax_pct = fm.instruction_overhead_ratio * 100.0
    cage_pct = _clamp_pct(fm.recommended_cage_reduction_pct)
    lean_budget = 3000
    budget_ratio = _clamp_pct((fm.instruction_tokens / max(1, lean_budget)) * 100.0)
    heal_rate = (
        (fm.auto_fix_count / fm.self_heal_checks * 100.0)
        if fm.self_heal_checks > 0
        else 0.0
    )

    top_model_dq = ev.model_matrix[0].avg_dq if ev.model_matrix else 0.0
    top_model_name = ev.model_matrix[0].model if ev.model_matrix else "none"

    ac = sk.action_counts or {}
    keep_n = ac.get("KEEP", 0)
    port_n = ac.get("PORTABILIZE", 0)
    merge_n = ac.get("MERGE", 0)
    prune_n = ac.get("PRUNE", 0)
    sk_denom = max(1, sk.total_skills)
    keep_w = keep_n / sk_denom * 100.0
    port_w = port_n / sk_denom * 100.0
    merge_w = merge_n / sk_denom * 100.0
    prune_w = prune_n / sk_denom * 100.0

    risk_tone = _risk_tone(rot.overall_risk_score)
    port_tone = _portability_tone(sk.avg_portability)
    shadow_section_html = _render_shadow_replay_html(shadow_replay)
    shadow_footer_span = (
        f'<span>SHADOW: {_esc(_short_path(shadow_replay.trace_path))}</span>'
        if (shadow_replay is not None and shadow_replay.trace_path)
        else ""
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Sovereign Meta-Harness Compiler - {_esc(receipt.run_id)}</title>
  <style>
    :root {{
      --bg-void: #050508;
      --bg-surface: #10111B;
      --bg-glass: rgba(16, 17, 27, 0.84);
      --bg-glass-elevated: rgba(22, 24, 38, 0.88);
      --border-hairline: rgba(255, 255, 255, 0.09);
      --border-strong: rgba(168, 85, 247, 0.34);
      --text-primary: #F3F4F6;
      --text-muted: #9CA3AF;
      --amethyst: #A855F7;
      --amethyst-glow: #C084FC;
      --cyan: #38BDF8;
      --emerald: #10B981;
      --amber: #F59E0B;
      --rose: #EF4444;
      --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Segoe UI", system-ui, sans-serif;
      --font-mono: "SF Mono", Menlo, Monaco, Consolas, "Liberation Mono", monospace;
    }}

    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}

    body {{
      background-color: var(--bg-void);
      background-image:
        radial-gradient(ellipse 68% 42% at 82% -6%, rgba(168, 85, 247, 0.16), transparent 62%),
        radial-gradient(ellipse 52% 36% at 14% 4%, rgba(56, 189, 248, 0.09), transparent 58%),
        radial-gradient(ellipse 60% 45% at 50% 100%, rgba(168, 85, 247, 0.08), transparent 65%);
      color: var(--text-primary);
      font-family: var(--font-sans);
      line-height: 1.5;
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
    }}

    .shell {{
      max-width: 1360px;
      margin: 0 auto;
      padding: 32px 24px 64px;
    }}

    .mono {{
      font-family: var(--font-mono);
    }}

    .muted {{
      color: var(--text-muted);
    }}

    .glass {{
      background: var(--bg-glass);
      border: 1px solid var(--border-hairline);
      border-radius: 16px;
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      box-shadow: 0 18px 46px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    }}

    .hero {{
      padding: 28px 30px;
      margin-bottom: 22px;
      position: relative;
      overflow: hidden;
    }}

    .hero::before {{
      content: "";
      position: absolute;
      inset: 0 0 auto 0;
      height: 2px;
      background: linear-gradient(90deg, transparent, var(--amethyst), var(--cyan), transparent);
      opacity: 0.9;
    }}

    .hero-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 20px;
    }}

    .eyebrow {{
      font-size: 11px;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: var(--amethyst-glow);
      margin-bottom: 6px;
    }}

    h1 {{
      font-size: clamp(24px, 3vw, 34px);
      font-weight: 650;
      letter-spacing: -0.02em;
      color: var(--text-primary);
    }}

    .hero-sub {{
      color: var(--text-muted);
      font-size: 13px;
      margin-top: 6px;
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
    }}

    .vbc-badge {{
      display: inline-flex;
      align-items: center;
      gap: 9px;
      padding: 10px 16px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 650;
      letter-spacing: 0.06em;
      border: 1px solid transparent;
    }}

    .vbc-badge .dot {{
      width: 9px;
      height: 9px;
      border-radius: 50%;
    }}

    .status-pass {{
      background: rgba(16, 185, 129, 0.12);
      border-color: rgba(16, 185, 129, 0.42);
      color: #6EE7B7;
      box-shadow: 0 0 24px rgba(16, 185, 129, 0.16);
    }}

    .status-pass .dot {{
      background: var(--emerald);
      box-shadow: 0 0 10px var(--emerald);
    }}

    .status-fail {{
      background: rgba(239, 68, 68, 0.14);
      border-color: rgba(239, 68, 68, 0.45);
      color: #FCA5A5;
      box-shadow: 0 0 24px rgba(239, 68, 68, 0.18);
    }}

    .status-fail .dot {{
      background: var(--rose);
      box-shadow: 0 0 10px var(--rose);
    }}

    .convergence-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 12px;
    }}

    .conv-pill {{
      background: rgba(5, 5, 8, 0.65);
      border: 1px solid var(--border-hairline);
      border-radius: 12px;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }}

    .conv-id {{
      font-size: 11px;
      color: var(--cyan);
    }}

    .conv-name {{
      font-size: 13px;
      font-weight: 600;
      color: var(--text-primary);
    }}

    .conv-role {{
      font-size: 12px;
      color: var(--text-muted);
    }}

    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 16px;
      margin-bottom: 22px;
    }}

    .kpi-card {{
      padding: 20px 22px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }}

    .kpi-label {{
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.11em;
      color: var(--text-muted);
    }}

    .kpi-value {{
      font-size: 30px;
      font-weight: 700;
      letter-spacing: -0.02em;
      line-height: 1.1;
    }}

    .kpi-sub {{
      font-size: 12px;
      color: var(--text-muted);
    }}

    .section {{
      padding: 24px 26px;
      margin-bottom: 22px;
    }}

    .section-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 10px;
      margin-bottom: 18px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border-hairline);
    }}

    .section-title {{
      font-size: 17px;
      font-weight: 620;
      letter-spacing: -0.01em;
    }}

    .section-ref {{
      font-size: 12px;
      color: var(--amethyst-glow);
    }}

    .split-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(380px, 1fr));
      gap: 22px;
      margin-bottom: 22px;
    }}

    .split-grid .section {{
      margin-bottom: 0;
    }}

    .gate-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 14px;
    }}

    .gate-card {{
      background: rgba(5, 5, 8, 0.56);
      border: 1px solid var(--border-hairline);
      border-radius: 12px;
      padding: 15px 16px;
    }}

    .gate-pass {{
      border-left: 3px solid var(--emerald);
    }}

    .gate-fail {{
      border-left: 3px solid var(--rose);
    }}

    .gate-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 6px;
    }}

    .gate-name {{
      font-size: 12px;
      font-weight: 600;
      color: var(--text-primary);
    }}

    .gate-metric {{
      font-size: 11px;
      color: var(--cyan);
      margin-bottom: 6px;
    }}

    .gate-detail {{
      font-size: 12px;
      color: var(--text-muted);
    }}

    .meter-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}

    .meter-stat {{
      background: rgba(5, 5, 8, 0.58);
      border: 1px solid var(--border-hairline);
      border-radius: 12px;
      padding: 14px 15px;
    }}

    .meter-k {{
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-muted);
      margin-bottom: 4px;
    }}

    .meter-v {{
      font-size: 21px;
      font-weight: 650;
      color: var(--text-primary);
    }}

    .meter-sub {{
      font-size: 11px;
      color: var(--text-muted);
      margin-top: 2px;
    }}

    .gauge-block {{
      background: rgba(5, 5, 8, 0.52);
      border: 1px solid var(--border-hairline);
      border-radius: 12px;
      padding: 14px 16px;
      margin-bottom: 12px;
    }}

    .gauge-label-row {{
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      margin-bottom: 8px;
    }}

    .bar-track {{
      width: 100%;
      height: 7px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.08);
      overflow: hidden;
    }}

    .bar-track.tall {{
      height: 10px;
    }}

    .bar-fill {{
      height: 100%;
      border-radius: 999px;
    }}

    .tone-amethyst {{ background: linear-gradient(90deg, #7E22CE, var(--amethyst-glow)); color: var(--amethyst-glow); }}
    .tone-cyan {{ background: linear-gradient(90deg, #0284C7, var(--cyan)); color: var(--cyan); }}
    .tone-emerald {{ background: linear-gradient(90deg, #059669, var(--emerald)); color: #34D399; }}
    .tone-amber {{ background: linear-gradient(90deg, #D97706, var(--amber)); color: #FBBF24; }}
    .tone-rose {{ background: linear-gradient(90deg, #DC2626, var(--rose)); color: #F87171; }}

    .risk-val {{
      background: none !important;
      font-weight: 650;
    }}

    .kpi-value.tone-emerald,
    .kpi-value.tone-amber,
    .kpi-value.tone-rose,
    .kpi-value.tone-cyan,
    .kpi-value.tone-amethyst {{
      background: none;
    }}

    .table-wrap {{
      overflow-x: auto;
      border: 1px solid var(--border-hairline);
      border-radius: 12px;
      background: rgba(5, 5, 8, 0.5);
    }}

    .table-scroll {{
      max-height: 440px;
      overflow-y: auto;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}

    th {{
      text-align: left;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.09em;
      color: var(--text-muted);
      padding: 11px 13px;
      background: rgba(16, 17, 27, 0.96);
      border-bottom: 1px solid var(--border-hairline);
      position: sticky;
      top: 0;
      z-index: 1;
    }}

    td {{
      padding: 10px 13px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
      vertical-align: middle;
    }}

    tr:last-child td {{
      border-bottom: none;
    }}

    tr:hover td {{
      background: rgba(168, 85, 247, 0.05);
    }}

    .num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}

    .path-cell {{
      max-width: 340px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-size: 12px;
    }}

    .small-cell {{
      font-size: 12px;
      max-width: 240px;
    }}

    .bar-cell {{
      min-width: 130px;
    }}

    .mini-metric {{
      display: flex;
      align-items: center;
      gap: 9px;
    }}

    .mini-metric > span {{
      min-width: 44px;
      text-align: right;
      font-size: 12px;
    }}

    .empty-cell, .empty-note {{
      color: var(--text-muted);
      font-size: 13px;
      padding: 18px;
      text-align: center;
    }}

    .cat-list {{
      display: flex;
      flex-direction: column;
      gap: 12px;
      margin-bottom: 18px;
    }}

    .cat-head {{
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      margin-bottom: 6px;
    }}

    .pill {{
      display: inline-flex;
      align-items: center;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.04em;
      white-space: nowrap;
      border: 1px solid transparent;
    }}

    .badge-emerald, .pillar-emerald {{
      background: rgba(16, 185, 129, 0.14);
      color: #6EE7B7;
      border-color: rgba(16, 185, 129, 0.35);
    }}

    .badge-amber {{
      background: rgba(245, 158, 11, 0.14);
      color: #FCD34D;
      border-color: rgba(245, 158, 11, 0.35);
    }}

    .badge-cyan, .pillar-cyan {{
      background: rgba(56, 189, 248, 0.14);
      color: #7DD3FC;
      border-color: rgba(56, 189, 248, 0.35);
    }}

    .badge-rose, .pillar-rose {{
      background: rgba(239, 68, 68, 0.14);
      color: #FCA5A5;
      border-color: rgba(239, 68, 68, 0.35);
    }}

    .badge-amethyst, .pillar-amethyst {{
      background: rgba(168, 85, 247, 0.16);
      color: #D8B4FE;
      border-color: rgba(168, 85, 247, 0.4);
    }}

    .badge-slate {{
      background: rgba(255, 255, 255, 0.06);
      color: var(--text-muted);
      border-color: var(--border-hairline);
    }}

    .stacked-bar {{
      display: flex;
      height: 12px;
      border-radius: 999px;
      overflow: hidden;
      background: rgba(255, 255, 255, 0.07);
      margin-bottom: 14px;
    }}

    .seg-keep {{ background: var(--emerald); }}
    .seg-port {{ background: var(--amber); }}
    .seg-merge {{ background: var(--cyan); }}
    .seg-prune {{ background: var(--rose); }}

    .action-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 16px;
    }}

    .paper-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 14px;
    }}

    .paper-card {{
      background: rgba(5, 5, 8, 0.62);
      border: 1px solid var(--border-hairline);
      border-radius: 14px;
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      transition: border-color 0.2s ease;
    }}

    .paper-card:hover {{
      border-color: var(--border-strong);
    }}

    .paper-top {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }}

    .arxiv-chip {{
      font-size: 12px;
      color: var(--cyan);
      font-weight: 600;
    }}

    .paper-tags {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}

    .paper-title {{
      font-size: 14px;
      font-weight: 620;
      color: var(--text-primary);
      line-height: 1.35;
    }}

    .paper-field {{
      font-size: 12px;
      color: var(--text-muted);
      line-height: 1.45;
    }}

    .field-k {{
      color: var(--text-primary);
      font-weight: 550;
    }}

    .paper-field.gain {{
      color: #A7F3D0;
    }}

    .footer {{
      margin-top: 26px;
      padding: 18px 22px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      font-size: 12px;
      color: var(--text-muted);
    }}

    .footer-paths {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
    }}
  </style>
</head>
<body>
  <main class="shell">
    <header class="glass hero">
      <div class="hero-top">
        <div>
          <div class="eyebrow mono">Metaventions AI // Black Amethyst Telemetry</div>
          <h1>Sovereign Meta-Harness Compiler</h1>
          <div class="hero-sub mono">
            <span>RUN: {_esc(receipt.run_id)}</span>
            <span>UTC: {_esc(receipt.created_at)}</span>
            <span>TRACE: {_esc(_short_path(receipt.run_dir))}</span>
          </div>
        </div>
        <div class="vbc-badge {vbc_cls} mono">
          <span class="dot"></span>
          <span>{_esc(vbc_label)}</span>
        </div>
      </div>

      <div class="convergence-grid">
        <div class="conv-pill">
          <span class="conv-id mono">arXiv:2603.28052</span>
          <span class="conv-name">Meta-Harness</span>
          <span class="conv-role">Outer loop + uncompressed trace filesystem</span>
        </div>
        <div class="conv-pill">
          <span class="conv-id mono">arXiv:2608.11095</span>
          <span class="conv-name">Catastrophic Remembering</span>
          <span class="conv-role">Instruction anti-rot + rationale provenance</span>
        </div>
        <div class="conv-pill">
          <span class="conv-id mono">arXiv:2605.06614</span>
          <span class="conv-name">SkillOS</span>
          <span class="conv-role">Cross-backbone Markdown skill curation</span>
        </div>
        <div class="conv-pill">
          <span class="conv-id mono">arXiv:2612.02442</span>
          <span class="conv-name">Freehand</span>
          <span class="conv-role">Shell + memory + context meter discipline</span>
        </div>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="glass kpi-card">
        <span class="kpi-label">Catastrophic Risk Score</span>
        <span class="kpi-value {risk_tone}">{rot.overall_risk_score:.1f}<span class="muted" style="font-size:16px"> / 100</span></span>
        <div class="bar-track"><div class="bar-fill {risk_tone}" style="width:{_clamp_pct(rot.overall_risk_score):.1f}%"></div></div>
        <span class="kpi-sub">{rot.scanned_files} files | {rot.total_rules} rules | {rot.provenance_coverage_pct:.1f}% provenance</span>
      </div>

      <div class="glass kpi-card">
        <span class="kpi-label">Instruction Context Tax</span>
        <span class="kpi-value tone-amethyst">{rot.total_tokens:,}<span class="muted" style="font-size:15px"> tok</span></span>
        <div class="bar-track"><div class="bar-fill tone-amethyst" style="width:{_clamp_pct(context_tax_pct * 4.0):.1f}%"></div></div>
        <span class="kpi-sub">{context_tax_pct:.2f}% of 128K | {rot.estimated_prunable_tokens:,} prunable ({rot.prunable_pct:.1f}%)</span>
      </div>

      <div class="glass kpi-card">
        <span class="kpi-label">Personal Eval Suite</span>
        <span class="kpi-value tone-cyan">{ev.task_count}<span class="muted" style="font-size:15px"> tasks</span></span>
        <div class="bar-track"><div class="bar-fill tone-cyan" style="width:{_clamp_pct(top_model_dq * 100.0):.1f}%"></div></div>
        <span class="kpi-sub">Lead model: {_esc(top_model_name)} (avg DQ {top_model_dq:.3f})</span>
      </div>

      <div class="glass kpi-card">
        <span class="kpi-label">SkillOS Portability</span>
        <span class="kpi-value {port_tone}">{sk.avg_portability:.1f}<span class="muted" style="font-size:16px"> / 100</span></span>
        <div class="bar-track"><div class="bar-fill {port_tone}" style="width:{_clamp_pct(sk.avg_portability):.1f}%"></div></div>
        <span class="kpi-sub">{sk.total_skills} skills | {sk.total_tokens:,} tokens | {keep_n} KEEP</span>
      </div>
    </section>

    <section class="glass section">
      <div class="section-head">
        <h2 class="section-title">Verify-Before-Commit Gate Matrix</h2>
        <span class="section-ref mono">arXiv:2601.05918 // Non-Destructive Guardrails</span>
      </div>
      <div class="gate-grid">
        {_render_gate_cards_html(receipt.gate_checks)}
      </div>
    </section>
    {shadow_section_html}

    <section class="glass section">
      <div class="section-head">
        <h2 class="section-title">Freehand Harness Meter</h2>
        <span class="section-ref mono">arXiv:2612.02442 // Shell + Memory + Meter</span>
      </div>
      <div class="meter-grid">
        <div class="meter-stat">
          <div class="meter-k">Shell Tool Calls</div>
          <div class="meter-v mono">{fm.shell_tool_calls:,}</div>
          <div class="meter-sub">Bash / Read / Edit / Write / Grep / Glob</div>
        </div>
        <div class="meter-stat">
          <div class="meter-k">Local Memory Items</div>
          <div class="meter-v mono">{fm.memory_items:,}</div>
          <div class="meter-sub">Papers + Findings + Sessions</div>
        </div>
        <div class="meter-stat">
          <div class="meter-k">Instruction Tokens</div>
          <div class="meter-v mono">{fm.instruction_tokens:,}</div>
          <div class="meter-sub">{context_tax_pct:.2f}% of 128K context</div>
        </div>
        <div class="meter-stat">
          <div class="meter-k">Self-Heal Remediation</div>
          <div class="meter-v mono">{fm.auto_fix_count:,} / {fm.self_heal_checks:,}</div>
          <div class="meter-sub">{heal_rate:.1f}% auto-fixed</div>
        </div>
      </div>

      <div class="gauge-block">
        <div class="gauge-label-row">
          <span>Instruction Footprint vs Freehand Lean Budget (3,000 tokens)</span>
          <span class="mono">{fm.instruction_tokens:,} / 3,000 tok</span>
        </div>
        <div class="bar-track tall">
          <div class="bar-fill tone-amethyst" style="width:{budget_ratio:.1f}%"></div>
        </div>
      </div>

      <div class="gauge-block" style="margin-bottom:0">
        <div class="gauge-label-row">
          <span>Recommended Cage Reduction (Prune Redundant Scaffolding)</span>
          <span class="mono">{fm.recommended_cage_reduction_pct:.1f}%</span>
        </div>
        <div class="bar-track tall">
          <div class="bar-fill tone-cyan" style="width:{cage_pct:.1f}%"></div>
        </div>
      </div>
    </section>

    <section class="glass section">
      <div class="section-head">
        <h2 class="section-title">Catastrophic Remembering Anti-Rot Audit</h2>
        <span class="section-ref mono">arXiv:2608.11095 // {rot.duplicate_rules} Duplicate Rules | {rot.estimated_prunable_tokens:,} Prunable Tokens</span>
      </div>
      <div class="table-wrap table-scroll">
        <table>
          <thead>
            <tr>
              <th>Instruction File</th>
              <th class="num">Lines</th>
              <th class="num">Tokens</th>
              <th class="num">Rules</th>
              <th>Provenance</th>
              <th class="num">Bloat Tok</th>
              <th class="num">Dupes</th>
              <th class="num">Stale</th>
              <th>Risk Score</th>
            </tr>
          </thead>
          <tbody>
            {_render_file_rows_html(rot.files)}
          </tbody>
        </table>
      </div>
    </section>

    <div class="split-grid">
      <section class="glass section">
        <div class="section-head">
          <h2 class="section-title">Personal Trajectory Eval Suite</h2>
          <span class="section-ref mono">{ev.task_count} Stratified Tasks</span>
        </div>
        <div class="cat-list">
          {_render_eval_categories_html(ev.by_category, ev.task_count)}
        </div>
        <div class="muted mono" style="font-size:11px">
          JSONL: {_esc(_short_path(ev.suite_path))}
        </div>
      </section>

      <section class="glass section">
        <div class="section-head">
          <h2 class="section-title">Cross-Model Empirical DQ Matrix</h2>
          <span class="section-ref mono">Live antigravity.db Telemetry</span>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th class="num">Samples</th>
                <th>Avg DQ</th>
                <th class="num">Min</th>
                <th class="num">Max</th>
              </tr>
            </thead>
            <tbody>
              {_render_model_rows_html(ev.model_matrix)}
            </tbody>
          </table>
        </div>
      </section>
    </div>

    <section class="glass section">
      <div class="section-head">
        <h2 class="section-title">SkillOS Portability &amp; Action Distribution</h2>
        <span class="section-ref mono">arXiv:2605.06614 // {sk.total_skills} Audited Skills</span>
      </div>

      <div class="stacked-bar" title="SkillOS action distribution">
        <div class="seg-keep" style="width:{keep_w:.2f}%"></div>
        <div class="seg-port" style="width:{port_w:.2f}%"></div>
        <div class="seg-merge" style="width:{merge_w:.2f}%"></div>
        <div class="seg-prune" style="width:{prune_w:.2f}%"></div>
      </div>

      <div class="action-strip">
        <span class="pill badge-emerald mono">KEEP: {keep_n}</span>
        <span class="pill badge-amber mono">PORTABILIZE: {port_n}</span>
        <span class="pill badge-cyan mono">MERGE: {merge_n}</span>
        <span class="pill badge-rose mono">PRUNE: {prune_n}</span>
      </div>

      <div class="table-wrap table-scroll">
        <table>
          <thead>
            <tr>
              <th>Skill</th>
              <th>Action</th>
              <th>Portability</th>
              <th class="num">Tokens</th>
              <th class="num">Usage</th>
              <th>Vendor-Lock Signals</th>
              <th>Overlaps</th>
            </tr>
          </thead>
          <tbody>
            {_render_skill_rows_html(sk.skills)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="glass section">
      <div class="section-head">
        <h2 class="section-title">Paper-to-Harness Shadow Replay Queue</h2>
        <span class="section-ref mono">arXiv:2603.28052 // {len(proposals)} Candidate Mutations</span>
      </div>
      <div class="paper-grid">
        {_render_paper_cards_html(proposals)}
      </div>
    </section>

    <footer class="glass footer mono">
      <div class="footer-paths">
        <span>DIFF: {_esc(_short_path(rot.candidate_diff_path or "-"))}</span>
        <span>EVAL: {_esc(_short_path(ev.suite_path or "-"))}</span>
        {shadow_footer_span}
      </div>
      <span>BLACK AMETHYST // PERSONAL SOVEREIGN HARNESS COMPILER</span>
    </footer>
  </main>
</body>
</html>
"""
    return _clean_text(doc)
