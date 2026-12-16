"""Phase 3: Antigravity Substrate Convergence Exporter.

Converges a verified Sovereign Meta-Harness Compiler run (`PROMOTE` Shadow-Replay
verdict + Anti-Rot pruned candidate rules + SkillOS audit + personal agents & MCPs)
into a single reversible Antigravity plugin at:

  ~/.gemini/config/plugins/<plugin_name>/

Source files under ~/.claude/ and ~/.codex/ are strictly read-only and never edited.
All employer-scoped (EZRA / Adecco) rules, skills, commands, and MCP servers remain
isolated in `ezra-workspace` and are excluded by construction.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import is_ezra_path, to_dict, utc_now_iso
from .store import COMPILER_HOME

DEFAULT_PLUGIN_NAME = "sovereign-harness"
DEFAULT_PLUGINS_ROOT = Path.home() / ".gemini" / "config" / "plugins"
DEFAULT_CLAUDE_HOME = Path.home() / ".claude"
DEFAULT_CLAUDE_JSON = Path.home() / ".claude.json"
DEFAULT_AGY_MCP_CONFIG = Path.home() / ".gemini" / "config" / "mcp_config.json"

MAX_RULE_BYTES = 24_000
DEFAULT_MAX_SKILLS = 30
DEFAULT_MAX_DESC_CHARS = 120

# High-leverage personal skills prioritized when packing inside Antigravity's
# customization context budget so built-in/other plugin skills are never evicted.
PINNED_CORE_SKILLS: tuple[str, ...] = (
    "harness-compiler",
    "deep-research",
    "ground-truth",
    "harness-build",
    "build-pipeline",
    "quality-sweep",
    "verification-loop",
    "unified-memory",
    "brain-sync",
    "memory-sync",
    "control-room",
    "supermax",
    "context-budget",
    "data-arch-guard",
    "mcp-server-patterns",
    "loop-design",
    "debug",
    "arch",
    "refactor",
    "test",
    "pr",
    "humanizer",
    "musk-algorithm",
    "security-scan",
    "notebooklm",
    "reconstruct-report",
    "gen-studio",
    "grok-studio",
    "higgsfield-studio",
    "cinematic-gen",
    "jobs",
    "o1-tracker",
)

# Sections in ~/.claude/CLAUDE.md that belong strictly to meta-vengine work and
# should load progressively via trigger: model_decision instead of always_on.
META_VENGINE_SECTION_PREFIXES: tuple[str, ...] = (
    "Overview",
    "Architecture",
    "Directory Structure",
    "Key Components",
    "Commands",
    "Testing",
    "Key Data Files",
    "Current Metrics",
    "Learned Patterns",
)

# Local daemon-dependent MCP gateways excluded from Antigravity convergence by default.
EXCLUDED_MCP_SERVERS = frozenset({"mcp_docker"})

# Employer-scoped MCP servers already managed by `ezra-workspace`.
EZRA_MCP_SERVERS = frozenset(
    {
        "asana",
        "contentful",
        "ezra-superharness",
        "gong",
        "gumloop",
        "gumloop-ground",
        "gumloop-substrate",
        "jev-routing",
        "notebooklm",
        "playwright-edge",
        "qualified",
        "substrate-conductor",
        "writer-substrate",
    }
)

# Documentation/index files in ~/.claude/skills that are not runnable skills.
SKIPPED_FLAT_SKILL_FILES = frozenset(
    {
        "ECC-VENDORED.md",
        "project-progress-README.md",
    }
)

# Antigravity built-in / reserved subagent names.
RESERVED_AGENT_NAMES = frozenset(
    {
        "self",
        "browser",
        "research",
        "deepagent",
        "review-agent",
        "image-generator",
    }
)

ALLOWED_MCP_KEYS = frozenset(
    {
        "command",
        "args",
        "env",
        "cwd",
        "url",
        "headers",
        "disabled",
        "variables",
    }
)

CLAUDE_TOOL_MAP: dict[str, list[str]] = {
    "read": ["read_file"],
    "glob": ["read_file"],
    "grep": ["read_file"],
    "edit": ["edit_file"],
    "multiedit": ["edit_file"],
    "write": ["write_file"],
    "bash": ["run_command", "manage_task"],
    "websearch": ["search_web"],
    "webfetch": ["search_web"],
}

DEFAULT_ALL_AGY_TOOLS = [
    "read_file",
    "edit_file",
    "write_file",
    "run_command",
    "manage_task",
    "search_web",
]

EZRA_CONTENT_MARKERS = (
    "helloezra.com",
    "ezra-workspace",
    "adecco.service-now.com",
    "dico-angelo_tag",
    "helloezra-bunch.monday.com",
)


@dataclass
class ConvergenceReport:
    plugin_name: str
    plugin_dir: str
    source_run_id: str
    source_replay_id: str
    replay_verdict: str
    token_reduction_pct: float
    avg_grounded_recall: float
    rules_written: list[dict[str, Any]] = field(default_factory=list)
    always_on_rule_bytes: int = 0
    skills_converged: list[str] = field(default_factory=list)
    commands_converged: list[str] = field(default_factory=list)
    skills_archived_to_index: list[str] = field(default_factory=list)
    skill_header_chars: int = 0
    agents_converged: list[str] = field(default_factory=list)
    mcps_converged: list[str] = field(default_factory=list)
    mcps_requiring_variables: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    removed_rule_sections: list[str] = field(default_factory=list)
    dropped_agent_tools: list[dict[str, Any]] = field(default_factory=list)
    validation_checks: list[dict[str, Any]] = field(default_factory=list)
    manifest_path: str = ""
    created_at: str = field(default_factory=utc_now_iso)


def _strip_em_dashes(text: str) -> str:
    return text.replace("\u2014", " - ").replace("\u2013", "-")


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", name.strip().lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return slug or "unnamed"


def _has_ezra_content(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in EZRA_CONTENT_MARKERS)


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Lightweight stdlib YAML frontmatter parser for simple key/value headers."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, text

    meta: dict[str, str] = {}
    current_key: str | None = None
    for raw in lines[1:end_idx]:
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if re.match(r"^[A-Za-z0-9_-]+\s*:", raw):
            key, _, val = raw.partition(":")
            k = key.strip().lower()
            v = val.strip()
            if v in (">", ">-", "|", "|-"):
                meta[k] = ""
                current_key = k
            else:
                if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                    v = v[1:-1]
                meta[k] = v
                current_key = k
        elif current_key and (raw.startswith(" ") or raw.startswith("\t")):
            addition = raw.strip()
            if addition.startswith("- "):
                prev = meta.get(current_key, "")
                meta[current_key] = f"{prev}, {addition[2:]}" if prev else addition[2:]
            else:
                prev = meta.get(current_key, "")
                meta[current_key] = f"{prev} {addition}".strip() if prev else addition

    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


def _derive_description(body: str, fallback_name: str) -> str:
    """Extract a clean one-line description from the opening paragraph if missing."""
    for para in re.split(r"\n\s*\n", body.strip()):
        cleaned_lines = []
        for ln in para.splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or s.startswith("```") or s.startswith("<!--"):
                continue
            cleaned_lines.append(re.sub(r"[*_`]+", "", s))
        joined = " ".join(cleaned_lines).strip()
        if len(joined) >= 12:
            desc = _strip_em_dashes(re.sub(r"\s+", " ", joined))
            return desc[:220].rstrip()
    return f"Personal workflow skill for {fallback_name}."


def _normalize_placeholders(body: str) -> str:
    """Replace Claude/Codex command argument tokens with Antigravity phrasing."""
    out = body
    out = re.sub(
        r"\$ARGUMENTS|\{\{\s*args\s*\}\}",
        "Apply this to what the user asked for.",
        out,
    )
    out = re.sub(r"(?<!\w)\$1(?!\w)", "the user's requested target", out)
    return _strip_em_dashes(out)


def _trim_description(text: str, max_chars: int = DEFAULT_MAX_DESC_CHARS) -> str:
    """Trim a skill description cleanly on a word boundary for context budget hygiene."""
    cleaned = _normalize_placeholders(re.sub(r"\s+", " ", text).strip())
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[: max_chars - 3].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{cut}..." if cut else cleaned[: max_chars - 3] + "..."


def _format_skill_md(
    name: str,
    description: str,
    body: str,
    *,
    max_desc_chars: int = DEFAULT_MAX_DESC_CHARS,
) -> str:
    clean_desc = _trim_description(description, max_chars=max_desc_chars)
    if not clean_desc:
        clean_desc = f"Personal workflow skill for {name}."
    yaml_desc = json.dumps(clean_desc, ensure_ascii=False)
    clean_body = _normalize_placeholders(body).strip()
    return f"---\nname: {name}\ndescription: {yaml_desc}\n---\n\n{clean_body}\n"


def _discover_existing_agy_skills(
    plugin_name: str,
    plugins_root: Path,
    extra_skill_roots: list[Path] | None = None,
) -> set[str]:
    """Collect skill names already loaded in Antigravity outside target plugin."""
    existing: set[str] = set()
    roots = list(extra_skill_roots or [])
    if not roots:
        home = Path.home()
        roots = [
            home / ".agents" / "skills",
            home / ".gemini" / "antigravity" / "global_skills",
            home / ".gemini" / "antigravity" / "builtin" / "skills",
        ]
    for root in roots:
        if not root.exists():
            continue
        for sk in root.rglob("SKILL.md"):
            existing.add(sk.parent.name.lower())

    if plugins_root.exists():
        for pdir in plugins_root.iterdir():
            if not pdir.is_dir() or pdir.name == plugin_name:
                continue
            for sk in pdir.rglob("SKILL.md"):
                existing.add(sk.parent.name.lower())
    return existing


def _discover_existing_agy_mcps(
    plugin_name: str,
    plugins_root: Path,
    agy_mcp_config: Path,
) -> set[str]:
    names: set[str] = set()
    if agy_mcp_config.exists():
        try:
            data = json.loads(agy_mcp_config.read_text(encoding="utf-8"))
            names.update(k.lower() for k in data.get("mcpServers", {}).keys())
        except (OSError, json.JSONDecodeError):
            pass
    if plugins_root.exists():
        for pdir in plugins_root.iterdir():
            if not pdir.is_dir() or pdir.name == plugin_name:
                continue
            mcfg = pdir / "mcp_config.json"
            if not mcfg.exists():
                continue
            try:
                data = json.loads(mcfg.read_text(encoding="utf-8"))
                names.update(k.lower() for k in data.get("mcpServers", {}).keys())
            except (OSError, json.JSONDecodeError):
                pass
    return names


def _strip_markdown_sections(text: str, heading_prefixes: tuple[str, ...]) -> tuple[str, list[str]]:
    """Remove level-2 markdown sections whose headings match given prefixes."""
    lines = text.splitlines()
    kept: list[str] = []
    removed: list[str] = []
    skipping = False
    for line in lines:
        if re.match(r"^##\s+", line):
            heading = re.sub(r"^##\s+", "", line).strip()
            if any(heading.lower().startswith(p.lower()) for p in heading_prefixes):
                skipping = True
                removed.append(heading)
                continue
            skipping = False
        if not skipping:
            kept.append(line)
    return "\n".join(kept).strip(), removed


def _split_markdown_sections(
    text: str,
    extract_prefixes: tuple[str, ...],
) -> tuple[str, str, list[str]]:
    """Split level-2 markdown sections into (remaining_text, extracted_text, extracted_headings)."""
    lines = text.splitlines()
    kept: list[str] = []
    extracted: list[str] = []
    extracted_headings: list[str] = []
    extracting = False
    for line in lines:
        if re.match(r"^##\s+", line):
            heading = re.sub(r"^##\s+", "", line).strip()
            if any(heading.lower().startswith(p.lower()) for p in extract_prefixes):
                extracting = True
                extracted_headings.append(heading)
            else:
                extracting = False
        if extracting:
            extracted.append(line)
        else:
            kept.append(line)
    return "\n".join(kept).strip(), "\n".join(extracted).strip(), extracted_headings


def _compile_sovereign_rules(
    claude_home: Path,
    *,
    run_id: str,
    replay_id: str,
    verdict: str,
    token_reduction_pct: float,
    avg_grounded_recall: float,
) -> tuple[dict[str, str], list[str]]:
    """Compile pruned, progressive-disclosure Antigravity rules from personal sources."""
    removed_sections: list[str] = []
    files: dict[str, str] = {}

    claude_md_path = claude_home / "CLAUDE.md"
    gotchas_path = claude_home / "rules" / "gotchas.md"
    browser_lanes_path = claude_home / "rules" / "browser-lanes.md"

    sections: list[str] = [
        "---",
        "trigger: always_on",
        "---",
        "",
        f"<!-- provenance: sovereign-meta-harness | run_id={run_id} | replay_id={replay_id} "
        f"| verdict={verdict} | token_reduction=-{token_reduction_pct:.2f}% "
        f"| grounded_recall={avg_grounded_recall * 100.0:.1f}% -->",
        "",
        "# Sovereign Personal Harness (Converged from ResearchGravity Substrate)",
        "",
        "Universal cross-repo personal and Metaventions AI invariants converged by `harness_compiler`.",
        "Employer-scoped work rules stay strictly isolated in their separate workspace plugin.",
        "Repo-specific `meta-vengine` architecture and CLI maps load on demand via `rules/meta-vengine.md`.",
        "",
    ]

    if claude_md_path.exists():
        raw_claude = claude_md_path.read_text(encoding="utf-8", errors="replace")
        # Strip EZRA/Copilot section (owned by ezra-workspace).
        cleaned, rem = _strip_markdown_sections(
            raw_claude,
            ("Company Copilot first",),
        )
        removed_sections.extend(f"CLAUDE.md: ## {r} (EZRA-scoped, owned by ezra-workspace)" for r in rem)
        cleaned = cleaned.replace("guidance to Claude Code", "guidance to the agent")
        cleaned = re.sub(r"^#\s+CLAUDE\.md\s*\n+", "", cleaned)
        cleaned = _strip_em_dashes(cleaned)

        # Progressively split meta-vengine-specific sections into a model_decision rule
        # so universal always_on context stays lean across unrelated workspaces.
        universal_part, mv_part, mv_headings = _split_markdown_sections(
            cleaned, META_VENGINE_SECTION_PREFIXES
        )
        # Drop leading meta-vengine intro sentence from universal_part if meta-vengine split occurred.
        if mv_headings:
            universal_part = re.sub(
                r"^This file provides guidance to the agent when working with the meta-vengine codebase\.\s*",
                "",
                universal_part,
            ).strip()
            if mv_part and not _has_ezra_content(mv_part):
                mv_rule = (
                    "---\n"
                    "trigger: model_decision\n"
                    'description: "Use when working on meta-vengine, DQ/HSRGS routing, '
                    'Cognitive OS, co-evolution scripts, or observatory dashboards."\n'
                    "---\n\n"
                    f"<!-- provenance: ~/.claude/CLAUDE.md | progressive_split={len(mv_headings)}_sections "
                    f"| run_id={run_id} -->\n\n"
                    "# Meta-Vengine Codebase Reference\n\n"
                    f"{mv_part}\n"
                )
                if len(mv_rule.encode("utf-8")) > MAX_RULE_BYTES:
                    raise ValueError(
                        f"Compiled rules/meta-vengine.md exceeds 24 KB limit "
                        f"({len(mv_rule.encode('utf-8'))} > {MAX_RULE_BYTES} bytes)."
                    )
                files["meta-vengine.md"] = mv_rule

        if universal_part and not _has_ezra_content(universal_part):
            sections.append("<!-- provenance: ~/.claude/CLAUDE.md | shadow_replay=PROMOTE -->")
            sections.append(universal_part.strip())
            sections.append("")

    if gotchas_path.exists():
        raw_gotchas = gotchas_path.read_text(encoding="utf-8", errors="replace")
        cleaned_g, rem_g = _strip_markdown_sections(
            raw_gotchas,
            ("Skills", "Multi-agent", "Browser autofill poisons credential fields"),
        )
        for r in rem_g:
            reason = (
                "Claude-Code-specific tool behavior"
                if r in ("Skills", "Multi-agent")
                else "EZRA Edge/Writer vendor gotcha, kept in ezra-workspace"
            )
            removed_sections.append(f"rules/gotchas.md: ## {r} ({reason})")
        cleaned_g = re.sub(r"^#\s+Gotchas\s*\n+", "## Production Gotchas\n\n", cleaned_g)
        cleaned_g = _strip_em_dashes(cleaned_g)
        if not _has_ezra_content(cleaned_g):
            sections.append("<!-- provenance: ~/.claude/rules/gotchas.md | verified_production=true -->")
            sections.append(cleaned_g.strip())
            sections.append("")

    agents_md = "\n".join(sections).strip() + "\n"
    if len(agents_md.encode("utf-8")) > MAX_RULE_BYTES:
        raise ValueError(
            f"Compiled rules/AGENTS.md exceeds Antigravity 24 KB limit "
            f"({len(agents_md.encode('utf-8'))} > {MAX_RULE_BYTES} bytes)."
        )
    files["AGENTS.md"] = agents_md

    if browser_lanes_path.exists():
        raw_bl = browser_lanes_path.read_text(encoding="utf-8", errors="replace")
        # Keep only the verified Chrome DevTools cdp-unlock gotcha as progressive disclosure.
        m = re.search(r"(##\s+Gotcha:.*)", raw_bl, flags=re.DOTALL)
        if m:
            gotcha_block = _strip_em_dashes(m.group(1).strip())
            removed_sections.append(
                "rules/browser-lanes.md: Claude-in-Chrome and ToolSearch lane block "
                "(replaced by Antigravity native browser subagent)"
            )
            files["browser-devtools-gotcha.md"] = (
                "---\n"
                "trigger: model_decision\n"
                'description: "Use when Chrome DevTools MCP fails with browser already running '
                'or userDataDir profile lock errors."\n'
                "---\n\n"
                "<!-- provenance: ~/.claude/rules/browser-lanes.md | verified=2026-07-01 -->\n\n"
                f"{gotcha_block}\n"
            )

    return files, removed_sections


def _render_harness_compiler_skill(archived_count: int = 0) -> str:
    archive_note = ""
    if archived_count > 0:
        archive_note = (
            "\n## On-Demand Archived Workflows\n\n"
            f"{archived_count} lower-frequency personal workflows are indexed in "
            "[archived_workflows.md](./references/archived_workflows.md) to keep Antigravity's "
            "live skill budget eviction-free. Read that file whenever Dico requests a niche "
            "personal slash command not listed in the active top skills.\n"
        )
    return _format_skill_md(
        name="harness-compiler",
        description=(
            "Run Sovereign Meta-Harness Compiler: anti-rot audit, 60-task shadow replay, "
            "SkillOS curation, and Antigravity plugin convergence."
        ),
        body=(
            "# Sovereign Meta-Harness Compiler\n\n"
            "Use this skill when Dico asks to audit instruction rot, build or replay the personal "
            "60-task trajectory eval suite, curate cross-backbone skills, backfill Top 100 papers, "
            "or re-converge Antigravity's `sovereign-harness` plugin from the ResearchGravity substrate.\n\n"
            "## Core Commands\n\n"
            "Run from `/Users/dicoangelo/projects/apps/researchgravity`:\n\n"
            "```bash\n"
            "# Full outer-loop compile + 60-task $0 deterministic shadow replay + Black Amethyst report\n"
            "python3 -m harness_compiler compile\n\n"
            "# Standalone shadow replay (add --live --limit 5 only if Dico explicitly approves LLM judging)\n"
            "python3 -m harness_compiler shadow-replay\n\n"
            "# Converge verified PROMOTE candidate into ~/.gemini/config/plugins/sovereign-harness\n"
            "python3 -m harness_compiler export-agy\n\n"
            "# Individual stages\n"
            "python3 -m harness_compiler audit\n"
            "python3 -m harness_compiler eval-build\n"
            "python3 -m harness_compiler skills\n"
            "python3 -m harness_compiler status\n"
            "```\n\n"
            "## Guardrails\n\n"
            "- Never touch employer-scoped paths or work plugins.\n"
            "- Default shadow replay is `$0` deterministic (`live=False`); ask before `--live`.\n"
            "- Open `~/.agent-core/harness-compiler/latest_report.html` after compiling if Dico wants the dashboard.\n"
            f"{archive_note}"
        ),
    )


def _convert_agent_file(src: Path, reserved: set[str]) -> tuple[str, str, list[str]]:
    """Convert a Claude Code subagent markdown file to Antigravity agent format."""
    raw = src.read_text(encoding="utf-8", errors="replace")
    meta, body = _parse_frontmatter(raw)
    raw_name = meta.get("name") or src.stem
    name = _slugify(raw_name)
    if name in reserved:
        name = f"claude-{name}"

    desc = meta.get("description") or _derive_description(body, name)
    desc = _strip_em_dashes(re.sub(r"\s+", " ", desc).strip())

    raw_tools = meta.get("tools", "").strip()
    mapped_tools: list[str] = []
    dropped: list[str] = []
    if not raw_tools:
        mapped_tools = list(DEFAULT_ALL_AGY_TOOLS)
    else:
        tokens = [t.strip() for t in re.split(r"[,\s]+", raw_tools.strip("[]")) if t.strip()]
        for tok in tokens:
            hits = CLAUDE_TOOL_MAP.get(tok.lower())
            if hits:
                for h in hits:
                    if h not in mapped_tools:
                        mapped_tools.append(h)
            else:
                dropped.append(tok)
        if not mapped_tools:
            mapped_tools = ["read_file"]

    tools_yaml = ", ".join(mapped_tools)
    clean_body = _strip_em_dashes(body).strip()
    rendered = (
        "---\n"
        f"name: {name}\n"
        f"description: {json.dumps(desc, ensure_ascii=False)}\n"
        "subagent: true\n"
        "mainAgent: false\n"
        f"tools: [{tools_yaml}]\n"
        "---\n\n"
        f"{clean_body}\n"
    )
    return name, rendered, dropped


def _convert_mcp_servers(
    claude_json_path: Path,
    *,
    existing_agy_mcps: set[str],
    skipped: list[dict[str, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert personal non-EZRA Claude Code MCP servers to Antigravity mcp_config.json."""
    servers: dict[str, Any] = {}
    vars_needed: list[dict[str, Any]] = []
    if not claude_json_path.exists():
        return servers, vars_needed

    try:
        raw = json.loads(claude_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        skipped.append({"item": str(claude_json_path), "reason": f"Could not parse JSON: {exc}"})
        return servers, vars_needed

    raw_servers = raw.get("mcpServers", {})
    if not isinstance(raw_servers, dict):
        return servers, vars_needed

    for name, cfg in sorted(raw_servers.items()):
        if not isinstance(cfg, dict):
            continue
        low = name.lower()
        if low in EXCLUDED_MCP_SERVERS:
            skipped.append(
                {
                    "item": f"mcp:{name}",
                    "reason": "Excluded local daemon gateway (Docker Desktop not required by Antigravity)",
                }
            )
            continue
        if low in EZRA_MCP_SERVERS or "ezra" in low or "adecco" in low:
            skipped.append(
                {"item": f"mcp:{name}", "reason": "EZRA/Adecco server already managed in ezra-workspace"}
            )
            continue

        # Skip legacy SSE transport
        url = cfg.get("url")
        if cfg.get("type") == "sse" or (isinstance(url, str) and url.rstrip("/").endswith("/sse")):
            skipped.append(
                {
                    "item": f"mcp:{name}",
                    "reason": "Legacy SSE transport (requires Streamable HTTP or npx -y mcp-remote bridge)",
                }
            )
            continue

        target_name = f"claude-{name}" if low in existing_agy_mcps else name
        out_cfg: dict[str, Any] = {}
        server_vars: list[dict[str, str]] = []

        if isinstance(url, str) and url.strip():
            out_cfg["url"] = url.strip()
            if isinstance(cfg.get("headers"), dict):
                out_cfg["headers"] = dict(cfg["headers"])
        else:
            cmd = cfg.get("command")
            if not isinstance(cmd, str) or not cmd.strip():
                skipped.append({"item": f"mcp:{name}", "reason": "Missing command or url"})
                continue
            out_cfg["command"] = cmd.strip()
            args = cfg.get("args", [])
            if isinstance(args, list):
                resolved_args = [os.path.expanduser(str(a)) for a in args]
                # Verify any absolute script file path referenced in args exists.
                missing_script = None
                for a in resolved_args:
                    if a.startswith("/") and a.endswith((".py", ".js", ".mjs", ".ts", ".sh")):
                        if not Path(a).exists():
                            missing_script = a
                            break
                if missing_script:
                    skipped.append(
                        {"item": f"mcp:{name}", "reason": f"Referenced script not found: {missing_script}"}
                    )
                    continue
                out_cfg["args"] = resolved_args
            if isinstance(cfg.get("cwd"), str) and cfg["cwd"].strip():
                out_cfg["cwd"] = str(Path(os.path.expanduser(cfg["cwd"])).resolve())
            if isinstance(cfg.get("env"), dict):
                clean_env: dict[str, str] = {}
                for ek, ev in cfg["env"].items():
                    sv = str(ev)
                    # Drop redundant passthrough env entries.
                    if sv in (f"${{{ek}}}", f"${ek}", f"${{env:{ek}}}"):
                        continue
                    # Rewrite ${env:X} or $X placeholders into ${X} + variable declaration.
                    m_env = re.fullmatch(r"\$\{(?:env:)?([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", sv)
                    if m_env:
                        var_name = m_env.group(1)
                        default_val = m_env.group(2)
                        clean_env[ek] = f"${{{var_name}}}"
                        desc = f"Value for {var_name}"
                        if default_val is not None:
                            desc += f" (default: {default_val})"
                        server_vars.append(
                            {
                                "name": var_name,
                                "title": var_name.replace("_", " ").title(),
                                "description": desc,
                            }
                        )
                    else:
                        clean_env[ek] = sv
                if clean_env:
                    out_cfg["env"] = clean_env

        if server_vars:
            out_cfg["variables"] = server_vars
            vars_needed.append({"server": target_name, "variables": [v["name"] for v in server_vars]})

        # Enforce allowed keys strictly.
        servers[target_name] = {k: v for k, v in out_cfg.items() if k in ALLOWED_MCP_KEYS}

    return servers, vars_needed


@dataclass
class _SkillCandidate:
    slug: str
    kind: str  # "dir_skill" | "flat_skill" | "command"
    src_path: Path
    description: str
    body: str
    copy_dir: Path | None = None
    rank_score: float = 0.0


def _build_skillos_scores(receipt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    scores: dict[str, dict[str, Any]] = {}
    for entry in receipt.get("skill_report", {}).get("skills", []) or []:
        if not isinstance(entry, dict):
            continue
        name = _slugify(str(entry.get("name", "")))
        if name:
            scores[name] = entry
    return scores


def _rank_skill_candidate(
    cand: _SkillCandidate,
    skillos_index: dict[str, dict[str, Any]],
) -> float:
    """Rank candidate skills for context-budget packing using SkillOS + core priority."""
    pinned_pos = {name: idx for idx, name in enumerate(PINNED_CORE_SKILLS)}
    score = 0.0
    if cand.slug in pinned_pos:
        # Preserve deterministic priority order for pinned Sovereign Core workflows.
        score += 1000.0 - float(pinned_pos[cand.slug]) * 5.0
    if cand.kind == "dir_skill":
        score += 40.0
    elif cand.kind == "flat_skill":
        score += 20.0
    else:
        score += 10.0

    audit = skillos_index.get(cand.slug)
    if audit:
        score += float(audit.get("usage_hits", 0)) * 15.0
        score += float(audit.get("portable_score", 0.0)) * 0.25
        action = str(audit.get("action", "")).upper()
        if action == "KEEP":
            score += 15.0
        elif action in ("MERGE", "PRUNE"):
            score -= 60.0
    return score


def _render_archived_workflows_index(archived: list[_SkillCandidate]) -> str:
    lines = [
        "# Archived Personal Workflows (On-Demand Index)",
        "",
        "These lower-frequency personal skills and slash commands were archived out of the active",
        "Antigravity skill header budget by SkillOS budget packing so built-in and core plugin",
        "skills are never evicted. Read any source file below on demand at zero context-budget cost.",
        "",
        "| Workflow | Kind | Source Path | Summary |",
        "|---|---|---|---|",
    ]
    for c in sorted(archived, key=lambda x: x.slug):
        summary = _trim_description(c.description, max_chars=110).replace("|", "/")
        lines.append(f"| `{c.slug}` | {c.kind} | `{c.src_path}` | {summary} |")
    lines.append("")
    return "\n".join(lines)


def export_antigravity_plugin(
    *,
    plugin_name: str = DEFAULT_PLUGIN_NAME,
    out_home: Path = COMPILER_HOME,
    plugins_root: Path = DEFAULT_PLUGINS_ROOT,
    claude_home: Path = DEFAULT_CLAUDE_HOME,
    claude_json: Path = DEFAULT_CLAUDE_JSON,
    agy_mcp_config: Path = DEFAULT_AGY_MCP_CONFIG,
    extra_skill_roots: list[Path] | None = None,
    include_commands: bool = True,
    include_agents: bool = True,
    include_mcps: bool = True,
    max_skills: int = DEFAULT_MAX_SKILLS,
    max_desc_chars: int = DEFAULT_MAX_DESC_CHARS,
    force: bool = False,
) -> ConvergenceReport:
    """Converge a verified compiler run into a reversible Antigravity plugin."""
    clean_name = _slugify(plugin_name)

    # 1. Verify substrate receipts and PROMOTE gate before touching disk.
    receipt_path = out_home / "latest_receipt.json"
    replay_path = out_home / "latest_shadow_replay.json"
    if not receipt_path.exists() or not replay_path.exists():
        raise FileNotFoundError(
            f"Missing compiled substrate artifacts in {out_home}. "
            "Run `python3 -m harness_compiler compile` first."
        )

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    replay = json.loads(replay_path.read_text(encoding="utf-8"))

    run_id = str(receipt.get("run_id", "unknown-run"))
    replay_id = str(replay.get("run_id", "unknown-replay"))
    verdict = str(replay.get("verdict", "HOLD"))
    token_reduction_pct = float(replay.get("token_reduction_pct", 0.0))
    avg_grounded_recall = float(replay.get("avg_grounded_recall", 0.0))

    if not force and verdict != "PROMOTE":
        raise ValueError(
            f"Verify-Before-Commit gate refused convergence: latest shadow-replay verdict is "
            f"{verdict!r} (expected 'PROMOTE'). Pass force=True to override."
        )

    plugin_dir = plugins_root / clean_name
    plugin_dir.mkdir(parents=True, exist_ok=True)

    # Clean managed subdirectories inside this plugin for idempotent convergence.
    for managed in ("rules", "skills", "agents"):
        sub = plugin_dir / managed
        if sub.exists():
            shutil.rmtree(sub)
        sub.mkdir(parents=True, exist_ok=True)

    skipped: list[dict[str, str]] = []
    existing_skills = _discover_existing_agy_skills(
        clean_name, plugins_root, extra_skill_roots=extra_skill_roots
    )
    existing_mcps = _discover_existing_agy_mcps(clean_name, plugins_root, agy_mcp_config)

    # 2. Converge compiled rules under 24 KB limit.
    rule_files, removed_sections = _compile_sovereign_rules(
        claude_home,
        run_id=run_id,
        replay_id=replay_id,
        verdict=verdict,
        token_reduction_pct=token_reduction_pct,
        avg_grounded_recall=avg_grounded_recall,
    )
    rules_written: list[dict[str, Any]] = []
    always_on_rule_bytes = 0
    for fname, content in rule_files.items():
        rpath = plugin_dir / "rules" / fname
        rpath.write_text(content, encoding="utf-8")
        rbytes = len(content.encode("utf-8"))
        trigger_mode = "always_on" if "trigger: always_on" in content[:120] else "model_decision"
        if trigger_mode == "always_on":
            always_on_rule_bytes += rbytes
        rules_written.append(
            {
                "file": f"rules/{fname}",
                "trigger": trigger_mode,
                "bytes": rbytes,
                "under_24kb": rbytes <= MAX_RULE_BYTES,
            }
        )

    # 3. Collect and budget-pack SkillOS bundle (preventing Antigravity context eviction).
    skillos_index = _build_skillos_scores(receipt)
    candidates: list[_SkillCandidate] = []
    seen_slugs: set[str] = {"harness-compiler"}

    claude_skills_dir = claude_home / "skills"
    if claude_skills_dir.exists():
        # 3a. Directory skills
        for entry in sorted(claude_skills_dir.iterdir()):
            if entry.name.startswith(".") or not entry.is_dir():
                continue
            skill_md = entry / "SKILL.md"
            if not skill_md.exists():
                continue
            if is_ezra_path(entry):
                skipped.append({"item": f"skill:{entry.name}", "reason": "EZRA-scoped (owned by ezra-workspace)"})
                continue
            slug = _slugify(entry.name)
            if slug in existing_skills or slug in seen_slugs:
                skipped.append({"item": f"skill:{entry.name}", "reason": "Already installed in Antigravity"})
                continue
            raw_md = skill_md.read_text(encoding="utf-8", errors="replace")
            if _has_ezra_content(raw_md):
                skipped.append({"item": f"skill:{entry.name}", "reason": "Contains EZRA tenant references"})
                continue
            meta, body = _parse_frontmatter(raw_md)
            desc = meta.get("description") or _derive_description(body, slug)
            cand = _SkillCandidate(
                slug=slug,
                kind="dir_skill",
                src_path=skill_md,
                description=desc,
                body=body,
                copy_dir=entry,
            )
            cand.rank_score = _rank_skill_candidate(cand, skillos_index)
            candidates.append(cand)
            seen_slugs.add(slug)

        # 3b. Flat .md skills (excluding vendored READMEs and duplicates)
        for entry in sorted(claude_skills_dir.glob("*.md")):
            if entry.name in SKIPPED_FLAT_SKILL_FILES:
                skipped.append({"item": f"skill:{entry.name}", "reason": "Documentation note, not a skill"})
                continue
            if is_ezra_path(entry):
                skipped.append({"item": f"skill:{entry.name}", "reason": "EZRA-scoped (owned by ezra-workspace)"})
                continue
            slug = _slugify(entry.stem)
            if slug in existing_skills or slug in seen_slugs:
                skipped.append({"item": f"skill:{entry.name}", "reason": "Already installed or duplicated"})
                continue
            raw_md = entry.read_text(encoding="utf-8", errors="replace")
            if _has_ezra_content(raw_md):
                skipped.append({"item": f"skill:{entry.name}", "reason": "Contains EZRA tenant references"})
                continue
            meta, body = _parse_frontmatter(raw_md)
            desc = meta.get("description") or _derive_description(body, slug)
            cand = _SkillCandidate(
                slug=slug,
                kind="flat_skill",
                src_path=entry,
                description=desc,
                body=body,
            )
            cand.rank_score = _rank_skill_candidate(cand, skillos_index)
            candidates.append(cand)
            seen_slugs.add(slug)

    # 3c. Personal slash commands -> Antigravity skills
    claude_cmds_dir = claude_home / "commands"
    if include_commands and claude_cmds_dir.exists():
        for entry in sorted(claude_cmds_dir.glob("*.md")):
            if is_ezra_path(entry) or "ezra" in entry.stem.lower():
                skipped.append({"item": f"command:{entry.stem}", "reason": "EZRA-scoped (owned by ezra-workspace)"})
                continue
            slug = _slugify(entry.stem)
            if slug in existing_skills or slug in seen_slugs:
                skipped.append({"item": f"command:{entry.stem}", "reason": "Already installed or covered by skill"})
                continue
            raw_md = entry.read_text(encoding="utf-8", errors="replace")
            if _has_ezra_content(raw_md):
                skipped.append({"item": f"command:{entry.stem}", "reason": "Contains EZRA tenant references"})
                continue
            meta, body = _parse_frontmatter(raw_md)
            desc = meta.get("description") or _derive_description(body, slug)
            cand = _SkillCandidate(
                slug=slug,
                kind="command",
                src_path=entry,
                description=desc,
                body=body,
            )
            cand.rank_score = _rank_skill_candidate(cand, skillos_index)
            candidates.append(cand)
            seen_slugs.add(slug)

    # Sort descending by SkillOS + core priority rank, then pack inside max_skills budget.
    candidates.sort(key=lambda c: (-c.rank_score, c.slug))
    if max_skills > 0:
        # Reserve 1 slot for native `harness-compiler`.
        slot_budget = max(0, max_skills - 1)
        active_cands = candidates[:slot_budget]
        archived_cands = candidates[slot_budget:]
    else:
        active_cands = candidates
        archived_cands = []

    skills_converged: list[str] = ["harness-compiler"]
    commands_converged: list[str] = []
    skills_archived_to_index = [c.slug for c in archived_cands]

    # Always emit native harness-compiler skill + on-demand archived workflows reference.
    hc_dir = plugin_dir / "skills" / "harness-compiler"
    hc_dir.mkdir(parents=True, exist_ok=True)
    (hc_dir / "SKILL.md").write_text(
        _render_harness_compiler_skill(archived_count=len(archived_cands)),
        encoding="utf-8",
    )
    if archived_cands:
        ref_dir = hc_dir / "references"
        ref_dir.mkdir(parents=True, exist_ok=True)
        (ref_dir / "archived_workflows.md").write_text(
            _render_archived_workflows_index(archived_cands),
            encoding="utf-8",
        )

    for cand in active_cands:
        dst_dir = plugin_dir / "skills" / cand.slug
        if cand.copy_dir is not None:
            shutil.copytree(cand.copy_dir, dst_dir, dirs_exist_ok=True)
        else:
            dst_dir.mkdir(parents=True, exist_ok=True)
        (dst_dir / "SKILL.md").write_text(
            _format_skill_md(cand.slug, cand.description, cand.body, max_desc_chars=max_desc_chars),
            encoding="utf-8",
        )
        if cand.kind == "command":
            commands_converged.append(cand.slug)
        else:
            skills_converged.append(cand.slug)

    # 4. Converge personal subagents.
    agents_converged: list[str] = []
    dropped_agent_tools: list[dict[str, Any]] = []
    claude_agents_dir = claude_home / "agents"
    if include_agents and claude_agents_dir.exists():
        for entry in sorted(claude_agents_dir.glob("*.md")):
            if is_ezra_path(entry):
                skipped.append({"item": f"agent:{entry.stem}", "reason": "EZRA-scoped"})
                continue
            name, rendered, dropped = _convert_agent_file(entry, set(RESERVED_AGENT_NAMES))
            (plugin_dir / "agents" / f"{name}.md").write_text(rendered, encoding="utf-8")
            agents_converged.append(name)
            if dropped:
                dropped_agent_tools.append({"agent": name, "dropped_tools": dropped})

    # 5. Converge personal non-EZRA MCP servers.
    mcps_converged: list[str] = []
    mcps_requiring_vars: list[dict[str, Any]] = []
    mcp_config_path = plugin_dir / "mcp_config.json"
    if include_mcps:
        mcp_servers, mcps_requiring_vars = _convert_mcp_servers(
            claude_json,
            existing_agy_mcps=existing_mcps,
            skipped=skipped,
        )
        if mcp_servers:
            mcp_payload = {"mcpServers": mcp_servers}
            mcp_config_path.write_text(json.dumps(mcp_payload, indent=2) + "\n", encoding="utf-8")
            try:
                os.chmod(mcp_config_path, 0o600)
            except OSError:
                pass
            mcps_converged = sorted(mcp_servers.keys())
        elif mcp_config_path.exists():
            mcp_config_path.unlink()
    elif mcp_config_path.exists():
        mcp_config_path.unlink()

    # 6. Write plugin.json with exact Antigravity schema fields.
    plugin_json_path = plugin_dir / "plugin.json"
    plugin_manifest = {
        "name": clean_name,
        "displayName": "Sovereign Meta-Harness",
        "version": "1.0.0",
        "description": (
            "Personal rules, SkillOS skills, subagents, and MCP servers converged from "
            "the ResearchGravity Sovereign Meta-Harness Compiler substrate."
        ),
    }
    plugin_json_path.write_text(json.dumps(plugin_manifest, indent=2) + "\n", encoding="utf-8")

    # 7. Self-verify JSON parsing, rule byte limits, frontmatter integrity, and zero leaks.
    validation_checks: list[dict[str, Any]] = []
    parsed_plugin = json.loads(plugin_json_path.read_text(encoding="utf-8"))
    validation_checks.append(
        {"name": "plugin_json_valid", "passed": parsed_plugin.get("name") == clean_name}
    )

    if mcp_config_path.exists():
        parsed_mcp = json.loads(mcp_config_path.read_text(encoding="utf-8"))
        validation_checks.append(
            {
                "name": "mcp_config_json_valid",
                "passed": isinstance(parsed_mcp.get("mcpServers"), dict)
                and len(parsed_mcp["mcpServers"]) == len(mcps_converged),
            }
        )

    all_rules_under_24k = all(r["under_24kb"] for r in rules_written)
    validation_checks.append({"name": "rules_under_24kb", "passed": all_rules_under_24k})

    bad_frontmatter: list[str] = []
    em_dash_files: list[str] = []
    ezra_leak_files: list[str] = []
    skill_header_chars = 0
    for sk_file in sorted((plugin_dir / "skills").rglob("SKILL.md")):
        txt = sk_file.read_text(encoding="utf-8", errors="replace")
        meta, _ = _parse_frontmatter(txt)
        if meta.get("name") != sk_file.parent.name or not meta.get("description"):
            bad_frontmatter.append(str(sk_file.relative_to(plugin_dir)))
        skill_header_chars += len(sk_file.parent.name) + len(str(sk_file)) + len(meta.get("description", ""))
        if "\u2014" in txt:
            em_dash_files.append(str(sk_file.relative_to(plugin_dir)))
        if _has_ezra_content(txt):
            ezra_leak_files.append(str(sk_file.relative_to(plugin_dir)))
    for r_file in sorted((plugin_dir / "rules").glob("*.md")):
        txt = r_file.read_text(encoding="utf-8", errors="replace")
        if "\u2014" in txt:
            em_dash_files.append(str(r_file.relative_to(plugin_dir)))
        if _has_ezra_content(txt):
            ezra_leak_files.append(str(r_file.relative_to(plugin_dir)))

    validation_checks.append(
        {
            "name": "skill_frontmatter_valid",
            "passed": len(bad_frontmatter) == 0,
            "detail": f"{len(bad_frontmatter)} invalid",
        }
    )
    validation_checks.append(
        {
            "name": "zero_em_dashes",
            "passed": len(em_dash_files) == 0,
            "detail": f"{len(em_dash_files)} files with em dashes",
        }
    )
    validation_checks.append(
        {
            "name": "zero_ezra_leak",
            "passed": len(ezra_leak_files) == 0,
            "detail": f"{len(ezra_leak_files)} files with EZRA markers",
        }
    )

    manifest_path = out_home / "latest_agy_convergence.json"
    report = ConvergenceReport(
        plugin_name=clean_name,
        plugin_dir=str(plugin_dir),
        source_run_id=run_id,
        source_replay_id=replay_id,
        replay_verdict=verdict,
        token_reduction_pct=token_reduction_pct,
        avg_grounded_recall=avg_grounded_recall,
        rules_written=rules_written,
        always_on_rule_bytes=always_on_rule_bytes,
        skills_converged=skills_converged,
        commands_converged=commands_converged,
        skills_archived_to_index=skills_archived_to_index,
        skill_header_chars=skill_header_chars,
        agents_converged=agents_converged,
        mcps_converged=mcps_converged,
        mcps_requiring_variables=mcps_requiring_vars,
        skipped=skipped,
        removed_rule_sections=removed_sections,
        dropped_agent_tools=dropped_agent_tools,
        validation_checks=validation_checks,
        manifest_path=str(manifest_path),
    )

    # Persist non-secret convergence receipt under compiler home (never inside plugin).
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(to_dict(report), indent=2) + "\n", encoding="utf-8")
    return report
