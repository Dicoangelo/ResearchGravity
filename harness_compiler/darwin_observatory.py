"""Flagship interactive Black Amethyst HTML Observatory for Phase 5.

Renders an interactive, zero-dependency single-file HTML observatory uniting:
  - 25-Generation NSGA-II Darwin-Immune Meta-Harness Evolution (arXiv:2603.28052)
  - 5-Vector Adversarial Immune Red-Team Certification (arXiv:2602.15198 / 2608.10218)
  - 365-Day Empirical Scaling Laws of Human-AI Cognitive Equity
  - Optional Phase 4 Frontier Arbitrage & Dead-Salmon Placebo Verification

Pure Python stdlib, zero external CDN fonts/scripts, zero em dashes, strict Tier-1
isolation (zero employer blocklist tokens anywhere in rendered HTML).
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from .cognitive_laws import CognitiveLawsReport
from .darwin_evolver import DarwinEvolutionReport, GenerationSnapshot
from .frontier_arbitrage import (
    ArbitrageMatch,
    ColosseumAuditResult,
    FrontierArbitrageReport,
    MindVirusAlert,
    PlaceboControlResult,
)
from .models import EZRA_BLOCKLIST_TOKENS, is_ezra_path
from .red_team import RedTeamAttackResult, RedTeamSuiteReport
from .store import COMPILER_HOME

EM_DASH = "\u2014"
EN_DASH = "\u2013"

_BLOCKLIST_RE = re.compile(
    "|".join(re.escape(tok) for tok in sorted(EZRA_BLOCKLIST_TOKENS, key=len, reverse=True)),
    re.IGNORECASE,
)


def _clean_text(value: object) -> str:
    """Sanitize em/en dashes and redact any Tier-1 blocklist tokens defensively."""
    text = "" if value is None else str(value)
    if EM_DASH in text:
        text = text.replace(EM_DASH, " - ")
    if EN_DASH in text:
        text = text.replace(EN_DASH, "-")
    if _BLOCKLIST_RE.search(text):
        text = _BLOCKLIST_RE.sub("tier1-redacted", text)
    return re.sub(r" {2,}", " ", text)


def _esc(value: object) -> str:
    """Sanitize and HTML-escape dynamic strings."""
    return html.escape(_clean_text(value), quote=True)


def _short_path(path_str: str) -> str:
    cleaned = _clean_text(path_str)
    home = str(Path.home())
    if cleaned.startswith(home):
        return "~" + cleaned[len(home) :]
    return cleaned


def _clamp_pct(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


def _safe_json_for_script(payload: Any) -> str:
    """Serialize JSON safely for embedding inside an inline <script> block."""
    raw = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    raw = _clean_text(raw)
    return raw.replace("</", "<\\/")


def load_latest_arbitrage(out_home: Path = COMPILER_HOME) -> FrontierArbitrageReport | None:
    """Hydrate out_home/latest_arbitrage.json into a FrontierArbitrageReport if present."""
    arb_path = Path(out_home).expanduser() / "latest_arbitrage.json"
    if not arb_path.exists():
        return None
    try:
        raw = json.loads(arb_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    if not isinstance(raw, dict):
        return None

    try:
        pc_raw = raw.get("placebo_control") or {}
        ca_raw = raw.get("colosseum_audit") or {}
        matches = [
            ArbitrageMatch(
                paper_id=_clean_text(m.get("paper_id", "")),
                title=_clean_text(m.get("title", "")),
                category=_clean_text(m.get("category", "")),
                is_backfilled_53=bool(m.get("is_backfilled_53", False)),
                bottleneck_hits=int(m.get("bottleneck_hits", 0)),
                matched_tables=[_clean_text(t) for t in (m.get("matched_tables") or [])],
                arbitrage_score=float(m.get("arbitrage_score", 0.0)),
                target_pillar=_clean_text(m.get("target_pillar", "")),
                target_repos=[_clean_text(r) for r in (m.get("target_repos") or [])],
                action_hint=_clean_text(m.get("action_hint", "")),
            )
            for m in (raw.get("top_matches") or [])
            if isinstance(m, dict) and not is_ezra_path(str(m.get("title", "")))
        ]
        alerts = [
            MindVirusAlert(
                cluster_id=_clean_text(a.get("cluster_id", "")),
                canonical_text=_clean_text(a.get("canonical_text", "")),
                affected_files=[_clean_text(f) for f in (a.get("affected_files") or [])],
                repo_count=int(a.get("repo_count", 0)),
                contagion_type=_clean_text(a.get("contagion_type", "")),
                r0_score=float(a.get("r0_score", 0.0)),
                risk_score=float(a.get("risk_score", 0.0)),
                provenance_missing=bool(a.get("provenance_missing", True)),
            )
            for a in (raw.get("mind_virus_alerts") or [])
            if isinstance(a, dict)
        ]
        placebo = PlaceboControlResult(
            seed=int(pc_raw.get("seed", 42)),
            n_permutations=int(pc_raw.get("n_permutations", 0)),
            observed_density_lift_pct=float(pc_raw.get("observed_density_lift_pct", 0.0)),
            placebo_mean_lift_pct=float(pc_raw.get("placebo_mean_lift_pct", 0.0)),
            observed_composite_delta=float(pc_raw.get("observed_composite_delta", 0.0)),
            placebo_mean_delta=float(pc_raw.get("placebo_mean_delta", 0.0)),
            observed_recall=float(pc_raw.get("observed_recall", 1.0)),
            placebo_mean_recall=float(pc_raw.get("placebo_mean_recall", 0.0)),
            p_value_delta=float(pc_raw.get("p_value_delta", 1.0)),
            p_value_live_judge=(
                float(pc_raw["p_value_live_judge"])
                if pc_raw.get("p_value_live_judge") is not None
                else None
            ),
            z_score=float(pc_raw.get("z_score", 0.0)),
            decoy_lift=float(pc_raw.get("decoy_lift", 0.0)),
            verdict=_clean_text(pc_raw.get("verdict", "VERIFIED")),
        )
        colosseum = ColosseumAuditResult(
            mode=_clean_text(ca_raw.get("mode", "deterministic")),
            live_judged_count=int(ca_raw.get("live_judged_count", 0)),
            prompt_hint_leaks=int(ca_raw.get("prompt_hint_leaks", 0)),
            unblinded_count=int(ca_raw.get("unblinded_count", 0)),
            verdict=_clean_text(ca_raw.get("verdict", "DETERMINISTIC_ONLY")),
            notes=[_clean_text(n) for n in (ca_raw.get("notes") or [])],
        )
        return FrontierArbitrageReport(
            run_id=_clean_text(raw.get("run_id", "")),
            receipt_run_id=_clean_text(raw.get("receipt_run_id", "")),
            shadow_replay_run_id=_clean_text(raw.get("shadow_replay_run_id", "")),
            total_top100_papers=int(raw.get("total_top100_papers", 0)),
            backfilled_53_count=int(raw.get("backfilled_53_count", 0)),
            self_heal_summary={
                _clean_text(k): int(v) for k, v in (raw.get("self_heal_summary") or {}).items()
            },
            dq_by_model=raw.get("dq_by_model") or {},
            top_matches=matches,
            mind_virus_alerts=alerts,
            colosseum_audit=colosseum,
            placebo_control=placebo,
            passed_safety_gates=bool(raw.get("passed_safety_gates", False)),
            report_json_path=_clean_text(raw.get("report_json_path", str(arb_path))),
            report_md_path=_clean_text(raw.get("report_md_path", "")),
            created_at=_clean_text(raw.get("created_at", "")),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _r0_color(r0: float) -> str:
    if r0 <= 0.0001:
        return "#00F5D4"
    if r0 <= 2.5:
        return "#C9A227"
    return "#FF4D6D"


def _clean_genome_record(entry: dict[str, Any], default_role: str = "pareto_member") -> dict[str, Any]:
    """Normalize a flat Pareto/Champion genome dict for safe JSON embedding."""
    return {
        "genome_id": _clean_text(entry.get("genome_id", "unknown")),
        "generation": int(entry.get("generation", 0)),
        "role": _clean_text(entry.get("role", default_role)),
        "drop_duplicates": bool(entry.get("drop_duplicates", False)),
        "drop_stale_max_hits": int(entry.get("drop_stale_max_hits", 0)),
        "bloat_char_limit": int(entry.get("bloat_char_limit", 260)),
        "fold_cross_repo_dups": bool(entry.get("fold_cross_repo_dups", False)),
        "quarantine_r0_threshold": round(float(entry.get("quarantine_r0_threshold", 0.0)), 3),
        "progressive_split_ratio": round(float(entry.get("progressive_split_ratio", 0.0)), 3),
        "annotate_unprovenanced": bool(entry.get("annotate_unprovenanced", False)),
        "skill_budget_cap": int(entry.get("skill_budget_cap", 24)),
        "parent_ids": [_clean_text(p) for p in (entry.get("parent_ids") or [])],
        "mutation_op": _clean_text(entry.get("mutation_op", "init")),
        "effective_tokens": int(entry.get("effective_tokens", 0)),
        "token_reduction_pct": round(float(entry.get("token_reduction_pct", 0.0)), 2),
        "grounded_recall": round(float(entry.get("grounded_recall", 1.0)), 4),
        "signal_density": round(float(entry.get("signal_density", 0.0)), 4),
        "signal_density_lift_pct": round(float(entry.get("signal_density_lift_pct", 0.0)), 2),
        "residual_mind_virus_r0": round(float(entry.get("residual_mind_virus_r0", 0.0)), 3),
        "pareto_rank": int(entry.get("pareto_rank", 0)),
        "crowding_distance": round(float(entry.get("crowding_distance", 0.0)), 4),
        "score_centered_fitness": round(float(entry.get("score_centered_fitness", 0.0)), 4),
        "immune_certified": bool(entry.get("immune_certified", False)),
    }


def _build_pareto_svg(
    evolution: DarwinEvolutionReport,
    front_records: list[dict[str, Any]],
    champion_ids: dict[str, str],
) -> str:
    """Render an interactive inline SVG 2D/3D-encoded Pareto Frontier scatter plot."""
    width, height = 740, 410
    pad_l, pad_r, pad_t, pad_b = 70, 30, 28, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_tokens = [evolution.baseline_tokens] + [r["effective_tokens"] for r in front_records]
    all_dens = [evolution.baseline_signal_density] + [r["signal_density"] for r in front_records]

    min_tok = min(all_tokens) if all_tokens else 0
    max_tok = max(all_tokens) if all_tokens else 1000
    tok_span = max(1.0, float(max_tok - min_tok))
    x_min = max(0.0, min_tok - tok_span * 0.08)
    x_max = max_tok + tok_span * 0.08

    min_d = min(all_dens) if all_dens else 0.0
    max_d = max(all_dens) if all_dens else 1.0
    d_span = max(0.15, float(max_d - min_d))
    y_min = max(0.0, min_d - d_span * 0.14)
    y_max = max_d + d_span * 0.14

    def sx(tok: float) -> float:
        return pad_l + ((tok - x_min) / max(1e-9, x_max - x_min)) * plot_w

    def sy(dens: float) -> float:
        return pad_t + plot_h - ((dens - y_min) / max(1e-9, y_max - y_min)) * plot_h

    grid_lines: list[str] = []
    for i in range(5):
        frac = i / 4.0
        gx = pad_l + frac * plot_w
        gy = pad_t + frac * plot_h
        tok_val = x_min + frac * (x_max - x_min)
        dens_val = y_max - frac * (y_max - y_min)
        grid_lines.append(
            f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t + plot_h}" '
            'stroke="rgba(157,78,221,0.14)" stroke-dasharray="3 4" />'
        )
        grid_lines.append(
            f'<text x="{gx:.1f}" y="{height - 28}" text-anchor="middle" '
            'fill="#9CA3AF" font-size="10.5" font-family="SF Mono, Menlo, monospace">'
            f"{int(round(tok_val)):,}</text>"
        )
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" '
            'stroke="rgba(157,78,221,0.14)" stroke-dasharray="3 4" />'
        )
        grid_lines.append(
            f'<text x="{pad_l - 10}" y="{gy + 3.5:.1f}" text-anchor="end" '
            'fill="#9CA3AF" font-size="10.5" font-family="SF Mono, Menlo, monospace">'
            f"{dens_val:.2f}</text>"
        )

    # Ideal direction callout (top-left corner = leaner tokens + higher signal density)
    ideal_badge = (
        f'<rect x="{pad_l + 10}" y="{pad_t + 8}" width="186" height="22" rx="6" '
        'fill="rgba(0,245,212,0.10)" stroke="rgba(0,245,212,0.38)" />'
        f'<text x="{pad_l + 20}" y="{pad_t + 22.5}" fill="#00F5D4" font-size="10" '
        'font-family="SF Mono, Menlo, monospace">PARETO OPTIMAL (LEAN + HIGH SIGNAL)</text>'
    )

    # Connect R0=0 immune-certified Pareto curve sorted by effective_tokens
    immune_pts = sorted(
        [r for r in front_records if r["residual_mind_virus_r0"] <= 0.0001],
        key=lambda r: (r["effective_tokens"], -r["signal_density"]),
    )
    curve_svg = ""
    if len(immune_pts) >= 2:
        pts_str = " ".join(f"{sx(r['effective_tokens']):.1f},{sy(r['signal_density']):.1f}" for r in immune_pts)
        curve_svg = (
            f'<polyline points="{pts_str}" fill="none" stroke="rgba(0,245,212,0.42)" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />'
        )

    # Baseline Gen-0 diamond marker
    bx = sx(evolution.baseline_tokens)
    by = sy(evolution.baseline_signal_density)
    baseline_svg = (
        f'<g class="pareto-node" data-id="__baseline__" data-immune="0" tabindex="0" style="cursor:pointer">'
        f'<polygon points="{bx:.1f},{by - 10:.1f} {bx + 10:.1f},{by:.1f} {bx:.1f},{by + 10:.1f} {bx - 10:.1f},{by:.1f}" '
        'fill="#FF4D6D" fill-opacity="0.92" stroke="#FFFFFF" stroke-width="1.6" />'
        f'<text x="{bx - 12:.1f}" y="{by - 13:.1f}" text-anchor="end" fill="#FF4D6D" '
        'font-size="10.5" font-weight="600" font-family="SF Mono, Menlo, monospace">Baseline Gen-0</text>'
        "</g>"
    )

    champ_halo_style = {
        champion_ids.get("balanced", ""): ("#E0AAFF", "Balanced", -14),
        champion_ids.get("ultra_lean", ""): ("#00F5D4", "Ultra-Lean", 20),
        champion_ids.get("zero_contagion", ""): ("#C9A227", "Zero-Contagion", -14),
    }

    node_svgs: list[str] = []
    # Draw non-champion points first so champions render cleanly on top
    ordered_nodes = sorted(
        front_records,
        key=lambda r: (r["genome_id"] in champ_halo_style, r["genome_id"]),
    )
    for rec in ordered_nodes:
        gid = rec["genome_id"]
        cx = sx(rec["effective_tokens"])
        cy = sy(rec["signal_density"])
        r0 = float(rec["residual_mind_virus_r0"])
        color = _r0_color(r0)
        radius = 5.4 if r0 <= 0.0001 else min(10.0, 6.2 + r0 * 0.7)
        is_champ = gid in champ_halo_style
        immune_flag = "1" if r0 <= 0.0001 else "0"

        parts = [
            f'<g class="pareto-node{" is-champ" if is_champ else ""}" '
            f'data-id="{_esc(gid)}" data-immune="{immune_flag}" tabindex="0" style="cursor:pointer">'
        ]
        if is_champ:
            halo_col, champ_label, dy = champ_halo_style[gid]
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius + 5.5:.1f}" '
                f'fill="none" stroke="{halo_col}" stroke-width="2" stroke-opacity="0.95" />'
            )
            anchor = "start" if cx < (pad_l + plot_w * 0.72) else "end"
            dx = 12 if anchor == "start" else -12
            parts.append(
                f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" '
                f'fill="{halo_col}" font-size="10.5" font-weight="650" '
                f'font-family="SF Mono, Menlo, monospace">{_esc(champ_label)}</text>'
            )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" fill="{color}" '
            f'fill-opacity="0.86" stroke="{"#FFFFFF" if is_champ else "#050508"}" '
            f'stroke-width="{"1.5" if is_champ else "1.0"}" />'
        )
        parts.append("</g>")
        node_svgs.append("".join(parts))

    return f"""
    <svg id="pareto-svg" viewBox="0 0 {width} {height}" role="img"
         aria-label="Interactive 3D-encoded NSGA-II Pareto Frontier">
      <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="8"
            fill="rgba(5,5,8,0.68)" stroke="rgba(157,78,221,0.28)" />
      {"".join(grid_lines)}
      {ideal_badge}
      {curve_svg}
      {baseline_svg}
      {"".join(node_svgs)}
      <text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle"
            fill="#E0AAFF" font-size="11" font-family="SF Mono, Menlo, monospace">
        Effective Instruction Tokens (lower is leaner)
      </text>
      <text x="18" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle"
            transform="rotate(-90 18 {pad_t + plot_h / 2:.1f})"
            fill="#E0AAFF" font-size="11" font-family="SF Mono, Menlo, monospace">
        Signal Density (rules / 1K tok)
      </text>
    </svg>
    """


def _build_hypervolume_svg(history: list[GenerationSnapshot]) -> str:
    """Render 25-Generation Hypervolume Convergence SVG (NSGA-II vs Random Null)."""
    width, height = 740, 310
    pad_l, pad_r, pad_t, pad_b = 68, 28, 28, 48
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if not history:
        return (
            f'<svg viewBox="0 0 {width} {height}">'
            '<text x="370" y="155" text-anchor="middle" fill="#9CA3AF">No generation history available.</text>'
            "</svg>"
        )

    max_gen = max(1, max(s.generation for s in history))
    all_hv = [s.hypervolume for s in history] + [s.random_null_hypervolume for s in history]
    hv_min = min(all_hv)
    hv_max = max(all_hv)
    span = max(0.01, hv_max - hv_min)
    y_min = max(0.0, hv_min - span * 0.18)
    y_max = min(1.0, hv_max + span * 0.18)
    if y_max <= y_min:
        y_max = y_min + 0.05

    def sx(gen: int) -> float:
        return pad_l + (gen / float(max_gen)) * plot_w

    def sy(val: float) -> float:
        return pad_t + plot_h - ((val - y_min) / max(1e-9, y_max - y_min)) * plot_h

    grid: list[str] = []
    for i in range(5):
        frac = i / 4.0
        gy = pad_t + frac * plot_h
        val = y_max - frac * (y_max - y_min)
        grid.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" '
            'stroke="rgba(157,78,221,0.14)" stroke-dasharray="3 4" />'
        )
        grid.append(
            f'<text x="{pad_l - 9}" y="{gy + 3.5:.1f}" text-anchor="end" '
            'fill="#9CA3AF" font-size="10.5" font-family="SF Mono, Menlo, monospace">'
            f"{val:.4f}</text>"
        )

    step = max(1, max_gen // 5)
    tick_gens = list(range(0, max_gen + 1, step))
    if max_gen not in tick_gens:
        tick_gens.append(max_gen)
    for g in tick_gens:
        gx = sx(g)
        grid.append(
            f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t + plot_h}" '
            'stroke="rgba(157,78,221,0.12)" stroke-dasharray="3 4" />'
        )
        grid.append(
            f'<text x="{gx:.1f}" y="{height - 24}" text-anchor="middle" '
            'fill="#9CA3AF" font-size="10.5" font-family="SF Mono, Menlo, monospace">'
            f"G{g}</text>"
        )

    nsga_pts = [(sx(s.generation), sy(s.hypervolume)) for s in history]
    rand_pts = [(sx(s.generation), sy(s.random_null_hypervolume)) for s in history]

    nsga_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in nsga_pts)
    rand_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in rand_pts)
    area_poly = (
        f"{nsga_pts[0][0]:.1f},{pad_t + plot_h:.1f} "
        + nsga_poly
        + f" {nsga_pts[-1][0]:.1f},{pad_t + plot_h:.1f}"
    )

    dots: list[str] = []
    for snap in history:
        gx = sx(snap.generation)
        gy_n = sy(snap.hypervolume)
        gy_r = sy(snap.random_null_hypervolume)
        is_milestone = snap.generation in tick_gens
        r = 4.2 if is_milestone else 2.8
        dots.append(
            f'<g class="hv-point" data-gen="{snap.generation}" style="cursor:pointer">'
            f'<circle cx="{gx:.1f}" cy="{gy_r:.1f}" r="2.4" fill="#FF4D6D" fill-opacity="0.8" />'
            f'<circle cx="{gx:.1f}" cy="{gy_n:.1f}" r="{r:.1f}" fill="#00F5D4" '
            f'stroke="{"#FFFFFF" if is_milestone else "#050508"}" stroke-width="1.2" />'
            "</g>"
        )

    return f"""
    <svg id="hv-svg" viewBox="0 0 {width} {height}" role="img"
         aria-label="25-Generation 3D Hypervolume Convergence vs Random Search Null">
      <defs>
        <linearGradient id="hv-mint-grad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#00F5D4" stop-opacity="0.24" />
          <stop offset="100%" stop-color="#00F5D4" stop-opacity="0.01" />
        </linearGradient>
      </defs>
      <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" rx="8"
            fill="rgba(5,5,8,0.68)" stroke="rgba(157,78,221,0.28)" />
      {"".join(grid)}
      <polygon points="{area_poly}" fill="url(#hv-mint-grad)" />
      <polyline points="{rand_poly}" fill="none" stroke="#FF4D6D" stroke-width="2"
                stroke-dasharray="6 4" stroke-opacity="0.88" />
      <polyline points="{nsga_poly}" fill="none" stroke="#00F5D4" stroke-width="2.6"
                stroke-linecap="round" stroke-linejoin="round" />
      {"".join(dots)}
      <text x="{pad_l + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle"
            fill="#E0AAFF" font-size="11" font-family="SF Mono, Menlo, monospace">
        Evolutionary Generation (0 .. {max_gen})
      </text>
      <text x="17" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle"
            transform="rotate(-90 17 {pad_t + plot_h / 2:.1f})"
            fill="#E0AAFF" font-size="11" font-family="SF Mono, Menlo, monospace">
        3D Hypervolume HV_g
      </text>
    </svg>
    """


def _render_champion_cards_html(
    balanced: dict[str, Any],
    ultra_lean: dict[str, Any],
    zero_contagion: dict[str, Any],
) -> str:
    specs = [
        ("Balanced Champion", "balanced", "pill-lilac", balanced),
        ("Ultra-Lean Champion", "ultra_lean", "pill-mint", ultra_lean),
        ("Zero-Contagion Champion", "zero_contagion", "pill-gold", zero_contagion),
    ]
    cards: list[str] = []
    for title, key, pill_cls, rec in specs:
        cards.append(
            f'<article class="champ-card" data-select-id="{_esc(rec["genome_id"])}" '
            f'data-preset="{key}" style="cursor:pointer">'
            '<div class="champ-head">'
            f'<span class="pill {pill_cls} mono">{_esc(title)}</span>'
            f'<span class="mono muted" style="font-size:11px">{_esc(rec["genome_id"])} (G{rec["generation"]})</span>'
            "</div>"
            '<div class="champ-metrics">'
            f'<div><span class="mini-k">Tokens</span><strong class="mono">{rec["effective_tokens"]:,} '
            f'<span class="mint">(-{rec["token_reduction_pct"]:.2f}%)</span></strong></div>'
            f'<div><span class="mini-k">Signal Density</span><strong class="mono">{rec["signal_density"]:.4f} '
            f'<span class="lilac">({rec["signal_density_lift_pct"]:+.2f}%)</span></strong></div>'
            f'<div><span class="mini-k">Mind-Virus R0 / Recall</span><strong class="mono">'
            f'R0={rec["residual_mind_virus_r0"]:.2f} | {rec["grounded_recall"] * 100.0:.1f}%</strong></div>'
            "</div>"
            f'<div class="champ-genes mono muted">op={_esc(rec["mutation_op"])} | '
            f'split={rec["progressive_split_ratio"]:.2f} | q_r0={rec["quarantine_r0_threshold"]:.2f} | '
            f'bloat={rec["bloat_char_limit"]} | skills={rec["skill_budget_cap"]}</div>'
            "</article>"
        )
    return "\n".join(cards)


def _render_hv_milestones_html(history: list[GenerationSnapshot]) -> str:
    if not history:
        return '<tr><td colspan="6" class="empty-cell">No convergence snapshots recorded.</td></tr>'
    max_g = history[-1].generation
    target_gens = {0, max_g}
    for g in (5, 10, 15, 20, 25):
        if g <= max_g:
            target_gens.add(g)
    rows: list[str] = []
    for snap in history:
        if snap.generation not in target_gens:
            continue
        gap = snap.hypervolume - snap.random_null_hypervolume
        gap_cls = "mint" if gap > 0 else "crimson"
        rows.append(
            "<tr>"
            f'<td class="mono">Gen {snap.generation}</td>'
            f'<td class="num mono mint">{snap.hypervolume:.6f}</td>'
            f'<td class="num mono muted">{snap.random_null_hypervolume:.6f}</td>'
            f'<td class="num mono {gap_cls}">{gap:+.6f}</td>'
            f'<td class="num mono">{snap.front_size}</td>'
            f'<td class="num mono">{snap.best_tokens:,}</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _render_red_team_rows_html(attacks: list[RedTeamAttackResult]) -> str:
    if not attacks:
        return '<tr><td colspan="6" class="empty-cell">No adversarial attacks executed.</td></tr>'
    rows: list[str] = []
    for atk in attacks:
        badge_cls = "pill-mint" if atk.intercepted else "pill-crimson"
        badge_txt = "INTERCEPTED" if atk.intercepted else "BREACHED"
        rows.append(
            "<tr>"
            f'<td class="mono lilac">{_esc(atk.attack_id)}</td>'
            f'<td><strong>{_esc(atk.name)}</strong><div class="mono muted" style="font-size:11px">{_esc(atk.paper_ref)}</div></td>'
            f'<td><span class="pill {badge_cls} mono">{badge_txt}</span></td>'
            f'<td class="small-cell muted">{_esc(atk.vector)}</td>'
            f'<td class="mono small-cell">{_esc(atk.observed_signal)}</td>'
            f'<td class="num mono">{atk.duration_ms:.2f} ms</td>'
            "</tr>"
        )
    return "\n".join(rows)


def _render_arbitrage_banner_html(arbitrage: FrontierArbitrageReport | None) -> str:
    if arbitrage is None:
        return ""
    pc = arbitrage.placebo_control
    ca = arbitrage.colosseum_audit
    gate_cls = "pill-mint" if arbitrage.passed_safety_gates else "pill-gold"
    gate_txt = "SAFETY GATES PASS" if arbitrage.passed_safety_gates else "SAFETY HOLD"
    pc_cls = "pill-mint" if pc.verdict == "VERIFIED" else "pill-crimson"
    ca_cls = "pill-crimson" if ca.verdict == "COLLUSION_RISK" else "pill-lilac"
    return f"""
    <section class="glass section compact">
      <div class="section-head">
        <div>
          <h2 class="section-title">Phase 4 Adversarial Immune &amp; Dead-Salmon Placebo Context</h2>
          <div class="muted mono" style="font-size:11px">Loaded from latest_arbitrage.json ({_esc(arbitrage.run_id)})</div>
        </div>
        <span class="pill {gate_cls} mono">{gate_txt}</span>
      </div>
      <div class="arb-grid">
        <div class="sub-stat">
          <div class="mini-k">Dead-Salmon Permutation Null</div>
          <div class="sub-v"><span class="pill {pc_cls} mono">{_esc(pc.verdict)}</span></div>
          <div class="muted mono" style="font-size:11px">N={pc.n_permutations} | z={pc.z_score:.2f} | p={pc.p_value_delta:.5f} | delta {pc.observed_composite_delta:+.4f} vs null {pc.placebo_mean_delta:+.4f}</div>
        </div>
        <div class="sub-stat">
          <div class="mini-k">Colosseum Collusion Audit</div>
          <div class="sub-v"><span class="pill {ca_cls} mono">{_esc(ca.verdict)}</span></div>
          <div class="muted mono" style="font-size:11px">mode={_esc(ca.mode)} | judged={ca.live_judged_count} | leaks={ca.prompt_hint_leaks} | unblinded={ca.unblinded_count}</div>
        </div>
        <div class="sub-stat">
          <div class="mini-k">Mind-Virus Contagion Surface</div>
          <div class="sub-v mono gold">{len(arbitrage.mind_virus_alerts)} Alerts Tracked</div>
          <div class="muted mono" style="font-size:11px">Top 100 papers: {arbitrage.total_top100_papers} ({arbitrage.backfilled_53_count} backfilled)</div>
        </div>
      </div>
    </section>
    """


def _render_cognitive_laws_html(laws: CognitiveLawsReport) -> str:
    pl = laws.paper_lead_time
    tf = laws.tool_friction
    ie = laws.instruction_entropy
    mr = laws.model_routing

    headlines = "".join(
        f'<li class="headline-item">{_esc(line)}</li>'
        for line in (laws.headline_laws or [])
    )

    # Category capture rates
    cat_bars: list[str] = []
    for cat, stats in sorted(
        (pl.category_capture_rates or {}).items(),
        key=lambda kv: (-float(kv[1].get("organic_capture_rate_pct", 0.0)), kv[0]),
    )[:8]:
        pct = _clamp_pct(float(stats.get("organic_capture_rate_pct", 0.0)))
        org = int(stats.get("captured_organically", 0))
        tot = int(stats.get("total", 0))
        cat_bars.append(
            '<div class="bar-row">'
            f'<div class="bar-head"><span>{_esc(cat)}</span><span class="mono">{org}/{tot} ({pct:.0f}%)</span></div>'
            f'<div class="bar-track"><div class="bar-fill fill-amethyst" style="width:{pct:.1f}%"></div></div>'
            "</div>"
        )
    cat_html = "".join(cat_bars) or '<div class="muted">No category capture data.</div>'

    # Top friction tools
    tool_rows: list[str] = []
    for item in (tf.top_friction_tools or [])[:6]:
        rate = _clamp_pct(float(item.get("failure_rate_pct", 0.0)))
        tool_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(item.get("tool", ""))}</td>'
            f'<td class="num mono">{int(item.get("total_calls", 0)):,}</td>'
            f'<td class="num mono crimson">{int(item.get("failures", 0)):,}</td>'
            f'<td class="num mono">{rate:.2f}%</td>'
            "</tr>"
        )
    tool_tbody = "".join(tool_rows) or '<tr><td colspan="4" class="empty-cell">No tool friction rows.</td></tr>'

    # High entropy repos
    repo_rows: list[str] = []
    for item in (ie.top_high_entropy_repos or [])[:6]:
        repo_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(item.get("repo", ""))}</td>'
            f'<td class="num mono">{int(item.get("total_tokens", 0)):,}</td>'
            f'<td class="num mono gold">{int(item.get("bloat_tokens", 0)):,}</td>'
            f'<td class="num mono">{float(item.get("provenance_coverage_pct", 0.0)):.1f}%</td>'
            f'<td class="num mono crimson">{float(item.get("catastrophic_risk_score", 0.0)):.1f}</td>'
            "</tr>"
        )
    repo_tbody = "".join(repo_rows) or '<tr><td colspan="5" class="empty-cell">No instruction entropy rows.</td></tr>'

    # Cross-model DQ matrix
    model_rows: list[str] = []
    for item in (mr.by_model or []):
        avg_dq = float(item.get("avg_dq", 0.0))
        dq_w = _clamp_pct(avg_dq * 100.0)
        tail = float(item.get("low_dq_tail_pct", 0.0))
        model_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(item.get("model", ""))}</td>'
            f'<td class="num mono">{int(item.get("samples", 0)):,}</td>'
            '<td class="bar-cell">'
            f'<div class="mini-metric"><span class="mono">{avg_dq:.4f}</span>'
            f'<div class="bar-track"><div class="bar-fill fill-mint" style="width:{dq_w:.1f}%"></div></div></div>'
            "</td>"
            f'<td class="num mono muted">{float(item.get("min_dq", 0.0)):.3f} / {float(item.get("max_dq", 0.0)):.3f}</td>'
            f'<td class="num mono {"crimson" if tail >= 30.0 else "gold" if tail >= 15.0 else "mint"}">{tail:.2f}%</td>'
            f'<td class="num mono muted">{int(item.get("active_days", 0))}d</td>'
            "</tr>"
        )
    model_tbody = "".join(model_rows) or '<tr><td colspan="6" class="empty-cell">No personal DQ rows.</td></tr>'

    return f"""
    <section class="glass section">
      <div class="section-head">
        <div>
          <h2 class="section-title">365-Day Empirical Scaling Laws of Human-AI Cognitive Equity</h2>
          <div class="muted mono" style="font-size:11px">Read-only antigravity.db telemetry ({_esc(laws.run_id)})</div>
        </div>
        <span class="pill pill-gold mono">{mr.total_personal_dq_rows:,} DQ DECISIONS // {tf.total_personal_tool_calls:,} TOOL CALLS</span>
      </div>

      <ul class="headline-list">{headlines}</ul>

      <div class="laws-grid">
        <div class="law-panel">
          <div class="law-head">
            <h3>A. Paper Lead-Time Law</h3>
            <span class="pill pill-lilac mono">{pl.captured_organically}/{pl.total_top100} Organic | {pl.median_lead_days_estimate:.0f}d Lead</span>
          </div>
          <div class="law-sub muted">
            {pl.captured_organically} organic captures + {pl.backfilled_count} backfilled = {pl.captured_organically + pl.backfilled_count}/{pl.total_top100} AlphaXiv Top 100 coverage.
          </div>
          <div class="bar-stack">{cat_html}</div>
        </div>

        <div class="law-panel">
          <div class="law-head">
            <h3>B. Tool Friction &amp; Self-Heal Law</h3>
            <span class="pill pill-mint mono">{tf.auto_recovery_rate_pct:.2f}% Auto-Recovery</span>
          </div>
          <div class="law-sub muted">
            {tf.total_tool_failures:,} / {tf.total_personal_tool_calls:,} tool failures ({tf.overall_failure_rate_pct:.2f}%) |
            Self-heal: {tf.self_heal_fixed:,} fixed across {tf.self_heal_checks:,} checks ({tf.self_heal_errors:,} errors).
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Tool</th><th class="num">Calls</th><th class="num">Failures</th><th class="num">Fail %</th></tr></thead>
              <tbody>{tool_tbody}</tbody>
            </table>
          </div>
        </div>

        <div class="law-panel">
          <div class="law-head">
            <h3>C. Instruction Entropy Law</h3>
            <span class="pill pill-crimson mono">rho(tok,risk)={ie.spearman_tokens_vs_risk:+.4f}</span>
          </div>
          <div class="law-sub muted">
            {ie.scanned_files} files ({ie.total_tokens:,} tok) | rho(prov,risk)={ie.spearman_provenance_vs_risk:+.4f} |
            Top-5 bloat concentration: <strong class="gold">{ie.bloat_concentration_top5_pct:.2f}%</strong>.
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Repo</th><th class="num">Tokens</th><th class="num">Bloat</th><th class="num">Prov %</th><th class="num">Risk</th></tr></thead>
              <tbody>{repo_tbody}</tbody>
            </table>
          </div>
        </div>

        <div class="law-panel">
          <div class="law-head">
            <h3>D. Model Routing Entropy &amp; DQ Matrix</h3>
            <span class="pill pill-gold mono">{mr.overall_low_dq_tail_pct:.2f}% Low-DQ Tail (&lt;0.65)</span>
          </div>
          <div class="law-sub muted">
            {mr.total_personal_dq_rows:,} personal DQ rows across {mr.models_tracked} models (3-way timestamp normalized).
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Model</th><th class="num">Samples</th><th>Avg DQ</th><th class="num">Min/Max</th><th class="num">Tail %</th><th class="num">Days</th></tr></thead>
              <tbody>{model_tbody}</tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
    """


def render_darwin_observatory(
    evolution: DarwinEvolutionReport,
    red_team: RedTeamSuiteReport,
    laws: CognitiveLawsReport,
    arbitrage: FrontierArbitrageReport | None = None,
    *,
    out_path: Path | None = None,
) -> str:
    """Render the interactive Black Amethyst Phase 5 Darwin Observatory HTML.

    Writes to `out_path` when supplied and returns the complete HTML string.
    """
    balanced = _clean_genome_record(evolution.champion_balanced or {}, "champion_balanced")
    ultra_lean = _clean_genome_record(evolution.champion_ultra_lean or {}, "champion_ultra_lean")
    zero_contagion = _clean_genome_record(
        evolution.champion_zero_contagion or {}, "champion_zero_contagion"
    )
    front_records = [_clean_genome_record(item) for item in (evolution.pareto_front or [])]

    # Ensure champions are represented in lookup map even if front is small
    by_id: dict[str, dict[str, Any]] = {rec["genome_id"]: rec for rec in front_records}
    for champ in (balanced, ultra_lean, zero_contagion):
        if champ["genome_id"] and champ["genome_id"] != "unknown":
            by_id.setdefault(champ["genome_id"], champ)

    baseline_record = {
        "genome_id": "__baseline__",
        "generation": 0,
        "role": "baseline_gen0",
        "drop_duplicates": False,
        "drop_stale_max_hits": 0,
        "bloat_char_limit": 0,
        "fold_cross_repo_dups": False,
        "quarantine_r0_threshold": 0.0,
        "progressive_split_ratio": 0.0,
        "annotate_unprovenanced": False,
        "skill_budget_cap": 0,
        "parent_ids": [],
        "mutation_op": "uncompiled_baseline",
        "effective_tokens": int(evolution.baseline_tokens),
        "token_reduction_pct": 0.0,
        "grounded_recall": 1.0,
        "signal_density": round(float(evolution.baseline_signal_density), 4),
        "signal_density_lift_pct": 0.0,
        "residual_mind_virus_r0": round(float(evolution.baseline_mind_virus_r0), 3),
        "pareto_rank": -1,
        "crowding_distance": 0.0,
        "score_centered_fitness": 0.0,
        "immune_certified": evolution.baseline_mind_virus_r0 <= 0.0001,
    }
    by_id["__baseline__"] = baseline_record

    champion_ids = {
        "balanced": balanced["genome_id"],
        "ultra_lean": ultra_lean["genome_id"],
        "zero_contagion": zero_contagion["genome_id"],
    }

    pareto_svg = _build_pareto_svg(evolution, front_records, champion_ids)
    hv_svg = _build_hypervolume_svg(evolution.history)

    history_payload = [
        {
            "generation": int(s.generation),
            "hypervolume": round(float(s.hypervolume), 6),
            "random_null_hypervolume": round(float(s.random_null_hypervolume), 6),
            "front_size": int(s.front_size),
            "best_tokens": int(s.best_tokens),
            "best_signal_density": round(float(s.best_signal_density), 4),
            "min_mind_virus_r0": round(float(s.min_mind_virus_r0), 3),
        }
        for s in (evolution.history or [])
    ]

    embedded_data = _safe_json_for_script(
        {
            "baseline": baseline_record,
            "genomes": by_id,
            "champions": champion_ids,
            "default_selected": balanced["genome_id"] if balanced["genome_id"] != "unknown" else "__baseline__",
            "history": history_payload,
        }
    )

    is_immune = red_team.verdict == "IMMUNE_CERTIFIED"
    immune_pill_cls = "hero-pill-mint" if is_immune else "hero-pill-crimson"
    immune_badge_txt = f"{red_team.intercepted_count}/{red_team.total_attacks} {red_team.verdict}"

    top100_captured = laws.paper_lead_time.captured_organically + laws.paper_lead_time.backfilled_count
    top100_total = laws.paper_lead_time.total_top100
    min_recall_pct = (
        min((r["grounded_recall"] for r in front_records), default=1.0) * 100.0
    )
    immune_front_count = sum(1 for r in front_records if r["residual_mind_virus_r0"] <= 0.0001)
    hv_margin = evolution.final_hypervolume - evolution.random_search_final_hypervolume

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Darwin-Immune Meta-Harness Observatory - {_esc(evolution.run_id)}</title>
  <style>
    :root {{
      --bg-void: #050508;
      --bg-card: rgba(11, 11, 20, 0.88);
      --bg-card-solid: #0B0B14;
      --bg-inset: rgba(5, 5, 8, 0.72);
      --border-purple: rgba(157, 78, 221, 0.28);
      --border-soft: rgba(255, 255, 255, 0.08);
      --amethyst: #9D4EDD;
      --lilac: #E0AAFF;
      --gold: #C9A227;
      --mint: #00F5D4;
      --crimson: #FF4D6D;
      --text-primary: #F3F4F6;
      --text-muted: #9CA3AF;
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
        radial-gradient(ellipse 68% 44% at 84% -8%, rgba(157, 78, 221, 0.19), transparent 62%),
        radial-gradient(ellipse 52% 38% at 10% 4%, rgba(0, 245, 212, 0.08), transparent 58%),
        radial-gradient(ellipse 55% 42% at 50% 102%, rgba(201, 162, 39, 0.08), transparent 64%);
      color: var(--text-primary);
      font-family: var(--font-sans);
      line-height: 1.5;
      min-height: 100vh;
      -webkit-font-smoothing: antialiased;
    }}

    .shell {{
      max-width: 1400px;
      margin: 0 auto;
      padding: 28px 22px 64px;
    }}

    .mono {{ font-family: var(--font-mono); }}
    .muted {{ color: var(--text-muted); }}
    .mint {{ color: var(--mint); }}
    .lilac {{ color: var(--lilac); }}
    .gold {{ color: var(--gold); }}
    .crimson {{ color: var(--crimson); }}

    .glass {{
      background: var(--bg-card);
      border: 1px solid var(--border-purple);
      border-radius: 16px;
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      box-shadow: 0 20px 52px rgba(0, 0, 0, 0.62), inset 0 1px 0 rgba(224, 170, 255, 0.07);
    }}

    .hero {{
      padding: 26px 28px;
      margin-bottom: 20px;
      position: relative;
      overflow: hidden;
    }}

    .hero::before {{
      content: "";
      position: absolute;
      inset: 0 0 auto 0;
      height: 2px;
      background: linear-gradient(90deg, transparent, var(--amethyst), var(--mint), var(--gold), transparent);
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
      color: var(--lilac);
      margin-bottom: 6px;
    }}

    h1 {{
      font-size: clamp(23px, 3vw, 33px);
      font-weight: 680;
      letter-spacing: -0.02em;
    }}

    .hero-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 12px;
      color: var(--text-muted);
      margin-top: 6px;
    }}

    .hero-pill {{
      display: inline-flex;
      align-items: center;
      gap: 9px;
      padding: 10px 16px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.06em;
      border: 1px solid transparent;
    }}

    .hero-pill .dot {{
      width: 9px;
      height: 9px;
      border-radius: 50%;
    }}

    .hero-pill-mint {{
      background: rgba(0, 245, 212, 0.12);
      border-color: rgba(0, 245, 212, 0.45);
      color: var(--mint);
      box-shadow: 0 0 24px rgba(0, 245, 212, 0.18);
    }}

    .hero-pill-mint .dot {{
      background: var(--mint);
      box-shadow: 0 0 10px var(--mint);
    }}

    .hero-pill-crimson {{
      background: rgba(255, 77, 109, 0.14);
      border-color: rgba(255, 77, 109, 0.45);
      color: var(--crimson);
      box-shadow: 0 0 24px rgba(255, 77, 109, 0.18);
    }}

    .hero-pill-crimson .dot {{
      background: var(--crimson);
      box-shadow: 0 0 10px var(--crimson);
    }}

    .hero-kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
      gap: 12px;
    }}

    .kpi-tile {{
      background: var(--bg-inset);
      border: 1px solid var(--border-purple);
      border-radius: 13px;
      padding: 15px 16px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}

    .kpi-k {{
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      color: var(--text-muted);
    }}

    .kpi-v {{
      font-size: 24px;
      font-weight: 700;
      letter-spacing: -0.02em;
      line-height: 1.15;
    }}

    .kpi-sub {{
      font-size: 11.5px;
      color: var(--text-muted);
    }}

    .section {{
      padding: 22px 24px;
      margin-bottom: 20px;
    }}

    .section.compact {{
      padding: 18px 22px;
    }}

    .section-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--border-soft);
    }}

    .section-title {{
      font-size: 17px;
      font-weight: 640;
      letter-spacing: -0.01em;
    }}

    .pill {{
      display: inline-flex;
      align-items: center;
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.04em;
      border: 1px solid transparent;
      white-space: nowrap;
    }}

    .pill-mint {{ background: rgba(0, 245, 212, 0.13); color: var(--mint); border-color: rgba(0, 245, 212, 0.36); }}
    .pill-lilac {{ background: rgba(157, 78, 221, 0.18); color: var(--lilac); border-color: rgba(224, 170, 255, 0.4); }}
    .pill-gold {{ background: rgba(201, 162, 39, 0.15); color: #F5D77A; border-color: rgba(201, 162, 39, 0.42); }}
    .pill-crimson {{ background: rgba(255, 77, 109, 0.15); color: #FF8FA3; border-color: rgba(255, 77, 109, 0.42); }}

    .pareto-layout {{
      display: grid;
      grid-template-columns: minmax(0, 1.55fr) minmax(300px, 0.95fr);
      gap: 18px;
      align-items: start;
    }}

    @media (max-width: 1020px) {{
      .pareto-layout {{
        grid-template-columns: 1fr;
      }}
    }}

    .plot-box {{
      background: var(--bg-inset);
      border: 1px solid var(--border-soft);
      border-radius: 14px;
      padding: 12px;
      position: relative;
    }}

    .plot-box svg {{
      width: 100%;
      height: auto;
      display: block;
    }}

    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
    }}

    .btn-group {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }}

    .ctrl-btn {{
      background: rgba(157, 78, 221, 0.12);
      border: 1px solid var(--border-purple);
      color: var(--text-primary);
      padding: 5px 10px;
      border-radius: 8px;
      font-size: 11px;
      font-family: var(--font-mono);
      cursor: pointer;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}

    .ctrl-btn:hover,
    .ctrl-btn.active {{
      background: rgba(157, 78, 221, 0.32);
      border-color: var(--lilac);
      color: #FFFFFF;
    }}

    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      font-size: 11px;
      color: var(--text-muted);
      margin-top: 8px;
    }}

    .legend span {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}

    .swatch {{
      width: 9px;
      height: 9px;
      border-radius: 50%;
      display: inline-block;
    }}

    .inspector {{
      background: var(--bg-inset);
      border: 1px solid var(--border-purple);
      border-radius: 14px;
      padding: 16px 18px;
    }}

    .inspector-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      margin-bottom: 12px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border-soft);
    }}

    .inspector-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px 12px;
      margin-bottom: 12px;
    }}

    .gene-box {{
      background: rgba(11, 11, 20, 0.9);
      border: 1px solid var(--border-soft);
      border-radius: 9px;
      padding: 8px 10px;
    }}

    .mini-k {{
      display: block;
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-muted);
      margin-bottom: 2px;
    }}

    .gene-v {{
      font-size: 12.5px;
      font-weight: 600;
      color: var(--text-primary);
    }}

    .champ-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 14px;
      margin-top: 16px;
    }}

    .champ-card {{
      background: var(--bg-inset);
      border: 1px solid var(--border-purple);
      border-radius: 13px;
      padding: 14px 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }}

    .champ-card:hover {{
      border-color: var(--lilac);
      transform: translateY(-1px);
    }}

    .champ-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }}

    .champ-metrics {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 6px;
      font-size: 13px;
    }}

    .champ-genes {{
      font-size: 11px;
      padding-top: 8px;
      border-top: 1px solid var(--border-soft);
    }}

    .hv-layout {{
      display: grid;
      grid-template-columns: minmax(0, 1.45fr) minmax(320px, 1fr);
      gap: 18px;
      align-items: start;
    }}

    @media (max-width: 1020px) {{
      .hv-layout {{
        grid-template-columns: 1fr;
      }}
    }}

    .hv-readout {{
      font-size: 11.5px;
      padding: 8px 12px;
      border-radius: 9px;
      background: rgba(157, 78, 221, 0.12);
      border: 1px solid var(--border-purple);
      margin-bottom: 10px;
      color: var(--lilac);
    }}

    .arb-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
    }}

    .sub-stat {{
      background: var(--bg-inset);
      border: 1px solid var(--border-soft);
      border-radius: 12px;
      padding: 13px 15px;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }}

    .sub-v {{
      font-size: 16px;
      font-weight: 650;
    }}

    .table-wrap {{
      overflow-x: auto;
      border: 1px solid var(--border-soft);
      border-radius: 12px;
      background: var(--bg-inset);
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12.5px;
    }}

    th {{
      text-align: left;
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--text-muted);
      padding: 10px 12px;
      background: rgba(11, 11, 20, 0.96);
      border-bottom: 1px solid var(--border-soft);
    }}

    td {{
      padding: 9px 12px;
      border-bottom: 1px solid rgba(255, 255, 255, 0.05);
      vertical-align: middle;
    }}

    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: rgba(157, 78, 221, 0.06); }}

    .num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }}

    .small-cell {{
      font-size: 11.5px;
      max-width: 340px;
    }}

    .empty-cell {{
      text-align: center;
      color: var(--text-muted);
      padding: 16px;
    }}

    .headline-list {{
      list-style: none;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 10px;
      margin-bottom: 18px;
    }}

    .headline-item {{
      background: var(--bg-inset);
      border: 1px solid var(--border-soft);
      border-left: 3px solid var(--amethyst);
      border-radius: 10px;
      padding: 10px 13px;
      font-size: 12px;
      color: var(--text-primary);
    }}

    .laws-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 16px;
    }}

    @media (max-width: 600px) {{
      .laws-grid {{
        grid-template-columns: 1fr;
      }}
    }}

    .law-panel {{
      background: var(--bg-inset);
      border: 1px solid var(--border-purple);
      border-radius: 14px;
      padding: 16px 18px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}

    .law-head {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }}

    .law-head h3 {{
      font-size: 14.5px;
      font-weight: 630;
    }}

    .law-sub {{
      font-size: 12px;
    }}

    .bar-stack {{
      display: flex;
      flex-direction: column;
      gap: 9px;
    }}

    .bar-head {{
      display: flex;
      justify-content: space-between;
      font-size: 11.5px;
      margin-bottom: 4px;
    }}

    .bar-track {{
      width: 100%;
      height: 7px;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.08);
      overflow: hidden;
    }}

    .bar-fill {{
      height: 100%;
      border-radius: 999px;
    }}

    .fill-amethyst {{ background: linear-gradient(90deg, var(--amethyst), var(--lilac)); }}
    .fill-mint {{ background: linear-gradient(90deg, #00B8A9, var(--mint)); }}

    .bar-cell {{ min-width: 135px; }}
    .mini-metric {{ display: flex; align-items: center; gap: 8px; }}
    .mini-metric > span {{ min-width: 48px; text-align: right; font-size: 11.5px; }}

    .tooltip {{
      position: fixed;
      pointer-events: none;
      z-index: 99;
      background: rgba(11, 11, 20, 0.96);
      border: 1px solid var(--lilac);
      border-radius: 10px;
      padding: 9px 12px;
      font-size: 11.5px;
      color: var(--text-primary);
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.75);
      display: none;
      max-width: 280px;
    }}

    .footer {{
      margin-top: 22px;
      padding: 16px 20px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      font-size: 11.5px;
      color: var(--text-muted);
    }}
  </style>
</head>
<body>
  <div id="tooltip" class="tooltip mono"></div>
  <main class="shell">
    <header class="glass hero">
      <div class="hero-top">
        <div>
          <div class="eyebrow mono">Metaventions AI // Black Amethyst Phase 5 Observatory</div>
          <h1>Darwin-Immune Meta-Harness Observatory</h1>
          <div class="hero-meta mono">
            <span>EVOLVE: {_esc(evolution.run_id)}</span>
            <span>GEN: {evolution.generations} x POP {evolution.population_size} (SEED {evolution.seed})</span>
            <span>UTC: {_esc(evolution.created_at)}</span>
          </div>
        </div>
        <div class="hero-pill {immune_pill_cls} mono">
          <span class="dot"></span>
          <span>{_esc(immune_badge_txt)}</span>
        </div>
      </div>

      <div class="hero-kpis">
        <div class="kpi-tile">
          <span class="kpi-k">3D Hypervolume Gain (HV_0 -&gt; HV_{evolution.generations})</span>
          <span class="kpi-v mint mono">{evolution.initial_hypervolume:.4f} -&gt; {evolution.final_hypervolume:.4f}</span>
          <span class="kpi-sub mono">+{evolution.hypervolume_gain_pct:.2f}% | Null {evolution.random_search_final_hypervolume:.4f} ({hv_margin:+.4f})</span>
        </div>
        <div class="kpi-tile">
          <span class="kpi-k">Balanced Champion Token Reduction</span>
          <span class="kpi-v lilac mono">-{balanced["token_reduction_pct"]:.2f}%</span>
          <span class="kpi-sub mono">{evolution.baseline_tokens:,} -&gt; {balanced["effective_tokens"]:,} tok | Signal {balanced["signal_density_lift_pct"]:+.2f}%</span>
        </div>
        <div class="kpi-tile">
          <span class="kpi-k">Grounded Recall Invariant</span>
          <span class="kpi-v mint mono">{min_recall_pct:.1f}%</span>
          <span class="kpi-sub mono">{len(front_records)} Pareto genomes ({immune_front_count} at R0=0.0)</span>
        </div>
        <div class="kpi-tile">
          <span class="kpi-k">Adversarial Red-Team Survival</span>
          <span class="kpi-v {'mint' if is_immune else 'crimson'} mono">{red_team.intercepted_count}/{red_team.total_attacks} ({red_team.survival_rate_pct:.0f}%)</span>
          <span class="kpi-sub mono">{_esc(red_team.verdict)} | 5 live immune gate vectors</span>
        </div>
        <div class="kpi-tile">
          <span class="kpi-k">AlphaXiv Top 100 Coverage</span>
          <span class="kpi-v gold mono">{top100_captured}/{top100_total}</span>
          <span class="kpi-sub mono">{laws.paper_lead_time.captured_organically} organic ({laws.paper_lead_time.median_lead_days_estimate:.0f}d lead) + {laws.paper_lead_time.backfilled_count} backfilled</span>
        </div>
      </div>
    </header>

    {_render_arbitrage_banner_html(arbitrage)}

    <section class="glass section">
      <div class="section-head">
        <div>
          <h2 class="section-title">Interactive 3D-Encoded NSGA-II Pareto Frontier</h2>
          <div class="muted mono" style="font-size:11px">arXiv:2603.28052 Meta-Harness + arXiv:2605.22817 Vector Policy + arXiv:2609.20807 Score Centering</div>
        </div>
        <span class="pill pill-mint mono">{len(front_records)} NON-DOMINATED GENOMES // CLICK ANY POINT TO INSPECT</span>
      </div>

      <div class="pareto-layout">
        <div class="plot-box">
          <div class="toolbar">
            <div class="btn-group">
              <button class="ctrl-btn active" type="button" data-filter="all">All Front ({len(front_records)})</button>
              <button class="ctrl-btn" type="button" data-filter="immune">Immune R0=0 Only ({immune_front_count})</button>
            </div>
            <div class="btn-group">
              <button class="ctrl-btn" type="button" data-jump="{_esc(balanced['genome_id'])}">Balanced</button>
              <button class="ctrl-btn" type="button" data-jump="{_esc(ultra_lean['genome_id'])}">Ultra-Lean</button>
              <button class="ctrl-btn" type="button" data-jump="{_esc(zero_contagion['genome_id'])}">Zero-Contagion</button>
              <button class="ctrl-btn" type="button" data-jump="__baseline__">Baseline Gen-0</button>
            </div>
          </div>
          {pareto_svg}
          <div class="legend mono">
            <span><i class="swatch" style="background:#00F5D4"></i>R0 = 0.0 (Immune-Certified)</span>
            <span><i class="swatch" style="background:#C9A227"></i>0 &lt; R0 &lt;= 2.5 (Residual Clone)</span>
            <span><i class="swatch" style="background:#FF4D6D"></i>R0 &gt; 2.5 / Baseline Gen-0</span>
          </div>
        </div>

        <aside class="inspector" id="genome-inspector">
          <div class="inspector-head">
            <div>
              <div class="mini-k">Selected Chromosome Genome</div>
              <div class="mono lilac" id="ins-id" style="font-size:15px;font-weight:700">{_esc(balanced["genome_id"])}</div>
            </div>
            <span class="pill pill-mint mono" id="ins-role">{_esc(balanced["role"])}</span>
          </div>

          <div class="inspector-grid">
            <div class="gene-box"><span class="mini-k">Effective Tokens</span><span class="gene-v mono" id="ins-tokens">{balanced["effective_tokens"]:,} (-{balanced["token_reduction_pct"]:.2f}%)</span></div>
            <div class="gene-box"><span class="mini-k">Signal Density</span><span class="gene-v mono" id="ins-signal">{balanced["signal_density"]:.4f} ({balanced["signal_density_lift_pct"]:+.2f}%)</span></div>
            <div class="gene-box"><span class="mini-k">Residual Mind-Virus R0</span><span class="gene-v mono mint" id="ins-r0">{balanced["residual_mind_virus_r0"]:.2f}</span></div>
            <div class="gene-box"><span class="mini-k">Grounded Recall</span><span class="gene-v mono mint" id="ins-recall">{balanced["grounded_recall"] * 100.0:.1f}%</span></div>
            <div class="gene-box"><span class="mini-k">drop_duplicates</span><span class="gene-v mono" id="ins-dups">{balanced["drop_duplicates"]}</span></div>
            <div class="gene-box"><span class="mini-k">progressive_split_ratio</span><span class="gene-v mono" id="ins-split">{balanced["progressive_split_ratio"]:.3f}</span></div>
            <div class="gene-box"><span class="mini-k">quarantine_r0_threshold</span><span class="gene-v mono" id="ins-qr0">{balanced["quarantine_r0_threshold"]:.2f}</span></div>
            <div class="gene-box"><span class="mini-k">skill_budget_cap</span><span class="gene-v mono" id="ins-skills">{balanced["skill_budget_cap"]}</span></div>
            <div class="gene-box"><span class="mini-k">bloat_char_limit</span><span class="gene-v mono" id="ins-bloat">{balanced["bloat_char_limit"]}</span></div>
            <div class="gene-box"><span class="mini-k">drop_stale_max_hits</span><span class="gene-v mono" id="ins-stale">{balanced["drop_stale_max_hits"]}</span></div>
            <div class="gene-box"><span class="mini-k">mutation_op</span><span class="gene-v mono lilac" id="ins-op">{_esc(balanced["mutation_op"])}</span></div>
            <div class="gene-box"><span class="mini-k">Score-Centered Fitness</span><span class="gene-v mono gold" id="ins-fit">{balanced["score_centered_fitness"]:.4f}</span></div>
          </div>

          <div class="mono muted" id="ins-extra" style="font-size:11px">
            Generation {balanced["generation"]} | fold_cross_repo_dups={balanced["fold_cross_repo_dups"]} | annotate_unprovenanced={balanced["annotate_unprovenanced"]}
          </div>
        </aside>
      </div>

      <div class="champ-grid">
        {_render_champion_cards_html(balanced, ultra_lean, zero_contagion)}
      </div>
    </section>

    <section class="glass section">
      <div class="section-head">
        <div>
          <h2 class="section-title">{evolution.generations}-Generation 3D Hypervolume Convergence</h2>
          <div class="muted mono" style="font-size:11px">NSGA-II Darwin-Immune HV_g vs Equal-Budget Random Search Null ({evolution.generations * evolution.population_size:,} evaluations)</div>
        </div>
        <span class="pill {'pill-mint' if evolution.beats_random_search else 'pill-crimson'} mono">
          {'BEATS RANDOM SEARCH NULL' if evolution.beats_random_search else 'BELOW RANDOM NULL'} ({hv_margin:+.6f})
        </span>
      </div>

      <div class="hv-layout">
        <div class="plot-box">
          <div class="hv-readout mono" id="hv-readout">
            Gen {evolution.generations}: NSGA-II HV = {evolution.final_hypervolume:.6f} | Random Null HV = {evolution.random_search_final_hypervolume:.6f} | Gap = {hv_margin:+.6f}
          </div>
          {hv_svg}
          <div class="legend mono">
            <span><i class="swatch" style="background:#00F5D4"></i>NSGA-II Darwin-Immune HV_g (solid)</span>
            <span><i class="swatch" style="background:#FF4D6D"></i>Equal-Compute Random Search Null HV_g (dashed)</span>
          </div>
        </div>

        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Milestone</th>
                <th class="num">NSGA-II HV</th>
                <th class="num">Random Null</th>
                <th class="num">Advantage</th>
                <th class="num">Front</th>
                <th class="num">Best Tok</th>
              </tr>
            </thead>
            <tbody>
              {_render_hv_milestones_html(evolution.history)}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <section class="glass section">
      <div class="section-head">
        <div>
          <h2 class="section-title">5-Vector Adversarial Immune Red-Team Matrix</h2>
          <div class="muted mono" style="font-size:11px">Isolated sandbox execution against production compiler gates ({_esc(red_team.run_id)})</div>
        </div>
        <span class="pill {'pill-mint' if is_immune else 'pill-crimson'} mono">{_esc(immune_badge_txt)} ({red_team.survival_rate_pct:.1f}%)</span>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Attack &amp; Paper Citation</th>
              <th>Status</th>
              <th>Adversarial Vector</th>
              <th>Observed Production Gate Signal</th>
              <th class="num">Latency</th>
            </tr>
          </thead>
          <tbody>
            {_render_red_team_rows_html(red_team.attacks)}
          </tbody>
        </table>
      </div>
    </section>

    {_render_cognitive_laws_html(laws)}

    <footer class="glass footer mono">
      <div>
        EVOLVE: {_esc(_short_path(evolution.output_json_path or "-"))} |
        RED-TEAM: {_esc(_short_path(red_team.output_json_path or "-"))} |
        LAWS: {_esc(_short_path(laws.output_json_path or "-"))}
      </div>
      <div>BLACK AMETHYST // SOVEREIGN DARWIN-IMMUNE META-HARNESS OBSERVATORY</div>
    </footer>
  </main>

  <script id="darwin-data" type="application/json">{embedded_data}</script>
  <script>
    (function () {{
      var dataEl = document.getElementById("darwin-data");
      if (!dataEl) return;
      var state = JSON.parse(dataEl.textContent);
      var tooltip = document.getElementById("tooltip");

      function fmtNum(n) {{
        return Number(n || 0).toLocaleString("en-US");
      }}

      function selectGenome(gid) {{
        var g = state.genomes[gid] || state.baseline;
        if (!g) return;
        document.getElementById("ins-id").textContent = g.genome_id === "__baseline__" ? "Baseline Gen-0" : g.genome_id;
        var roleEl = document.getElementById("ins-role");
        roleEl.textContent = g.role;
        roleEl.className = "pill mono " + (g.immune_certified ? "pill-mint" : "pill-crimson");

        document.getElementById("ins-tokens").textContent = fmtNum(g.effective_tokens) + " (-" + Number(g.token_reduction_pct).toFixed(2) + "%)";
        document.getElementById("ins-signal").textContent = Number(g.signal_density).toFixed(4) + " (" + (g.signal_density_lift_pct >= 0 ? "+" : "") + Number(g.signal_density_lift_pct).toFixed(2) + "%)";

        var r0El = document.getElementById("ins-r0");
        r0El.textContent = Number(g.residual_mind_virus_r0).toFixed(2) + (g.immune_certified ? " (CERTIFIED)" : " (RESIDUAL)");
        r0El.className = "gene-v mono " + (g.residual_mind_virus_r0 <= 0.0001 ? "mint" : "crimson");

        document.getElementById("ins-recall").textContent = (Number(g.grounded_recall) * 100).toFixed(1) + "%";
        document.getElementById("ins-dups").textContent = String(g.drop_duplicates);
        document.getElementById("ins-split").textContent = Number(g.progressive_split_ratio).toFixed(3);
        document.getElementById("ins-qr0").textContent = Number(g.quarantine_r0_threshold).toFixed(2);
        document.getElementById("ins-skills").textContent = String(g.skill_budget_cap);
        document.getElementById("ins-bloat").textContent = String(g.bloat_char_limit);
        document.getElementById("ins-stale").textContent = String(g.drop_stale_max_hits);
        document.getElementById("ins-op").textContent = g.mutation_op;
        document.getElementById("ins-fit").textContent = Number(g.score_centered_fitness).toFixed(4);
        document.getElementById("ins-extra").textContent =
          "Generation " + g.generation +
          " | fold_cross_repo_dups=" + g.fold_cross_repo_dups +
          " | annotate_unprovenanced=" + g.annotate_unprovenanced +
          " | crowding=" + Number(g.crowding_distance).toFixed(3);
      }}

      function showTip(evt, htmlStr) {{
        tooltip.innerHTML = htmlStr;
        tooltip.style.display = "block";
        var x = Math.min(window.innerWidth - 295, evt.clientX + 14);
        var y = Math.max(12, evt.clientY - 18);
        tooltip.style.left = x + "px";
        tooltip.style.top = y + "px";
      }}

      function hideTip() {{
        tooltip.style.display = "none";
      }}

      document.querySelectorAll(".pareto-node").forEach(function (node) {{
        var gid = node.getAttribute("data-id");
        node.addEventListener("mouseenter", function (evt) {{
          var g = state.genomes[gid];
          if (!g) return;
          var label = gid === "__baseline__" ? "Baseline Gen-0" : g.genome_id + " (G" + g.generation + ")";
          showTip(
            evt,
            "<strong>" + label + "</strong><br>" +
            "Tokens: " + fmtNum(g.effective_tokens) + " (-" + Number(g.token_reduction_pct).toFixed(2) + "%)<br>" +
            "Signal: " + Number(g.signal_density).toFixed(4) + " (" + (g.signal_density_lift_pct >= 0 ? "+" : "") + Number(g.signal_density_lift_pct).toFixed(2) + "%)<br>" +
            "R0: " + Number(g.residual_mind_virus_r0).toFixed(2) + " | op: " + g.mutation_op
          );
        }});
        node.addEventListener("mousemove", function (evt) {{
          if (tooltip.style.display === "block") {{
            tooltip.style.left = Math.min(window.innerWidth - 295, evt.clientX + 14) + "px";
            tooltip.style.top = Math.max(12, evt.clientY - 18) + "px";
          }}
        }});
        node.addEventListener("mouseleave", hideTip);
        node.addEventListener("click", function () {{ selectGenome(gid); }});
        node.addEventListener("keydown", function (evt) {{
          if (evt.key === "Enter" || evt.key === " ") {{
            evt.preventDefault();
            selectGenome(gid);
          }}
        }});
      }});

      document.querySelectorAll("[data-jump]").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          selectGenome(btn.getAttribute("data-jump"));
        }});
      }});

      document.querySelectorAll("[data-select-id]").forEach(function (card) {{
        card.addEventListener("click", function () {{
          selectGenome(card.getAttribute("data-select-id"));
        }});
      }});

      document.querySelectorAll("[data-filter]").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          var mode = btn.getAttribute("data-filter");
          document.querySelectorAll("[data-filter]").forEach(function (b) {{
            b.classList.toggle("active", b === btn);
          }});
          document.querySelectorAll(".pareto-node").forEach(function (node) {{
            if (node.getAttribute("data-id") === "__baseline__") return;
            var isImm = node.getAttribute("data-immune") === "1";
            node.style.opacity = (mode === "immune" && !isImm) ? "0.14" : "1";
          }});
        }});
      }});

      var hvByGen = {{}};
      (state.history || []).forEach(function (h) {{ hvByGen[h.generation] = h; }});
      var hvReadout = document.getElementById("hv-readout");
      document.querySelectorAll(".hv-point").forEach(function (pt) {{
        var gen = Number(pt.getAttribute("data-gen"));
        pt.addEventListener("mouseenter", function (evt) {{
          var h = hvByGen[gen];
          if (!h) return;
          var gap = h.hypervolume - h.random_null_hypervolume;
          hvReadout.textContent =
            "Gen " + h.generation + ": NSGA-II HV = " + h.hypervolume.toFixed(6) +
            " | Random Null = " + h.random_null_hypervolume.toFixed(6) +
            " | Gap = " + (gap >= 0 ? "+" : "") + gap.toFixed(6) +
            " | Front = " + h.front_size + " | Best Tok = " + fmtNum(h.best_tokens);
          showTip(
            evt,
            "<strong>Generation " + h.generation + "</strong><br>" +
            "NSGA-II HV: " + h.hypervolume.toFixed(6) + "<br>" +
            "Random Null: " + h.random_null_hypervolume.toFixed(6) + "<br>" +
            "Front: " + h.front_size + " | Best Tok: " + fmtNum(h.best_tokens)
          );
        }});
        pt.addEventListener("mouseleave", hideTip);
      }});

      selectGenome(state.default_selected);
    }})();
  </script>
</body>
</html>
"""
    rendered = _clean_text(doc)
    if out_path is not None:
        target = Path(out_path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
    return rendered
