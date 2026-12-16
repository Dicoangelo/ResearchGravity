"""Catastrophic Remembering Anti-Rot Auditor (arXiv:2608.11095).

Audits CLAUDE.md and AGENTS.md instruction files for rule rot, missing
provenance / latent rationale, cross-file duplication, telemetry grounding,
and token bloat. Strictly read-only against live instruction files and
antigravity.db; emits non-destructive candidate patches only.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from harness_compiler.models import (
    FileRotSummary,
    RotAuditReport,
    RuleRecord,
    estimate_tokens,
    is_ezra_path,
)
from harness_compiler.store import ANTIGRAVITY_DB, open_antigravity_ro

INSTRUCTION_FILENAMES: frozenset[str] = frozenset({"CLAUDE.md", "AGENTS.md"})
EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        ".graveyard",
        ".backups",
        "__pycache__",
    }
)
DEFAULT_MAX_DEPTH: int = 3
LEAN_TOKEN_THRESHOLD: int = 1500
DUPLICATE_JACCARD_THRESHOLD: float = 0.72
BLOAT_RULE_TOKEN_THRESHOLD: int = 60

# Markdown parsing regexes
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_LIST_ITEM_RE = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+(.+)$")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:-]+\|[\s|:-]*$")
_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_STANDALONE_COMMENT_START_RE = re.compile(r"^(\s*)<!--")
_BOLD_DIRECTIVE_RE = re.compile(r"\*\*[^*]{2,80}\*\*")
_BADGE_OR_LINK_ONLY_RE = re.compile(r"^\s*(?:!\[[^\]]*\]\([^)]+\)\s*)+$")
_WHITESPACE_RE = re.compile(r"\s+")

# Directive & guardrail regexes
_ACTIONABLE_KEYWORD_RE = re.compile(
    r"\b(?:NEVER|ALWAYS|MUST|DO NOT|DON'T|AVOID|PREFER|ENSURE|REQUIRED|"
    r"MANDATORY|FORBIDDEN|PROHIBITED|CRITICAL|STRICT|ONLY|VERIFY|CHECK|"
    r"RUN|USE|KEEP|STOP|FAIL|REQUIRE)\b",
    re.IGNORECASE,
)
_CRITICAL_GUARDRAIL_RE = re.compile(
    r"(?:\b(?:NEVER|ALWAYS|MUST|DO NOT|FORBIDDEN|MANDATORY|PROHIBITED|CRITICAL)\b|"
    r"\*\*(?:never|always|must|do not|critical|mandatory|warning|important|forbidden)\b)",
)

# Provenance / latent rationale regexes (arXiv:2608.11095)
_ARXIV_REF_RE = re.compile(r"\barXiv:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)
_PR_REF_RE = re.compile(r"\b(?:PR|pull\s*request|issue)\s*#\d+\b", re.IGNORECASE)
_COMMIT_REF_RE = re.compile(r"\bcommit\s+[0-9a-f]{7,40}\b", re.IGNORECASE)
_DATE_REF_RE = re.compile(r"\b202[4-9]-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?\b")
_INCIDENT_REF_RE = re.compile(
    r"\b(?:INC-\d+|SEV-?\d+|incident\s+[A-Za-z0-9#_-]+|postmortem|audit\s+pass(?:es)?)\b",
    re.IGNORECASE,
)
_CAUSAL_CUE_RE = re.compile(
    r"(?<!-)\b(?:"
    r"because|why:|rationale:|reason:|since\s+(?:v?\d|202\d|[a-z]+\s+[a-z]+)|"
    r"fixes|fixed|prevents|preventing|avoids|mitigates|due\s+to|caused\s+by|"
    r"to\s+avoid|to\s+prevent|otherwise|so\s+that|in\s+order\s+to|workaround\s+for|"
    r"regression|caught\s+in|discovered\s+when"
    r")\b",
    re.IGNORECASE,
)
_PARENTHETICAL_RE = re.compile(r"\(([^()]{8,220})\)")
_PAREN_RATIONALE_RE = re.compile(
    r"(?<!-)\b(?:because|why|since|fixes|fixed|prevents|avoids|otherwise|"
    r"pep\s*\d+|arxiv|pr\s*#|commit|202[4-9]-|incident|breaks?|broke|fails?|failed|"
    r"race|deadlock|corrupt|leak|crash|oom|timeout|offline|fallback|required\s+by)\b",
    re.IGNORECASE,
)
_COMMENT_RATIONALE_PREFIX_RE = re.compile(
    r"^\s*(?:why|rationale|provenance|reason|because|context|ref|since|fixes|prevents)\s*:",
    re.IGNORECASE,
)

# Boilerplate heuristics
_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "this file provides guidance to claude code",
    "when working with code in this repository",
    "this document describes",
    "table of contents",
    "getting started with this repository",
    "welcome to the",
)

# Tokenization helpers
_ALNUM_TOKEN_RE = re.compile(r"[a-z0-9]+")
_BACKTICK_RE = re.compile(r"`([^`]{2,80})`")
_FILENAME_RE = re.compile(
    r"\b[A-Za-z0-9_.-]+\.(?:py|ts|tsx|js|jsx|json|jsonl|sql|db|md|sh|toml|yaml|yml|html|css)\b"
)
_TECH_IDENT_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9]*(?:[_-][a-zA-Z0-9]+)+\b")
_CAMEL_CASE_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+")

# Generic English words excluded from domain telemetry matching
_TELEMETRY_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "above",
        "action",
        "active",
        "after",
        "agent",
        "agents",
        "all",
        "also",
        "always",
        "and",
        "any",
        "apply",
        "are",
        "auto",
        "avoid",
        "back",
        "base",
        "based",
        "because",
        "been",
        "before",
        "being",
        "below",
        "best",
        "between",
        "both",
        "build",
        "built",
        "call",
        "calls",
        "can",
        "case",
        "change",
        "changes",
        "check",
        "clean",
        "clear",
        "code",
        "command",
        "commands",
        "commit",
        "common",
        "complete",
        "config",
        "context",
        "core",
        "create",
        "current",
        "custom",
        "data",
        "date",
        "default",
        "delete",
        "dir",
        "directory",
        "docs",
        "does",
        "done",
        "dont",
        "each",
        "edit",
        "empty",
        "end",
        "ensure",
        "entry",
        "error",
        "errors",
        "every",
        "exact",
        "example",
        "existing",
        "fail",
        "failed",
        "file",
        "files",
        "find",
        "first",
        "fix",
        "fixed",
        "fixes",
        "flag",
        "flow",
        "follow",
        "following",
        "for",
        "format",
        "from",
        "full",
        "function",
        "general",
        "get",
        "good",
        "group",
        "guide",
        "handle",
        "has",
        "have",
        "help",
        "here",
        "high",
        "history",
        "home",
        "how",
        "include",
        "index",
        "info",
        "init",
        "input",
        "install",
        "into",
        "issue",
        "issues",
        "item",
        "items",
        "just",
        "keep",
        "key",
        "keys",
        "last",
        "layer",
        "level",
        "like",
        "line",
        "lines",
        "link",
        "list",
        "live",
        "load",
        "local",
        "log",
        "logs",
        "long",
        "main",
        "make",
        "manage",
        "many",
        "markdown",
        "match",
        "meta",
        "method",
        "mode",
        "model",
        "models",
        "module",
        "more",
        "most",
        "move",
        "must",
        "name",
        "named",
        "names",
        "need",
        "needs",
        "never",
        "new",
        "next",
        "node",
        "none",
        "not",
        "note",
        "notes",
        "null",
        "number",
        "object",
        "once",
        "one",
        "only",
        "open",
        "option",
        "order",
        "other",
        "out",
        "output",
        "over",
        "overview",
        "package",
        "page",
        "part",
        "pass",
        "path",
        "paths",
        "pattern",
        "patterns",
        "plan",
        "point",
        "post",
        "prefer",
        "print",
        "process",
        "project",
        "projects",
        "prompt",
        "public",
        "pull",
        "push",
        "query",
        "quick",
        "rate",
        "raw",
        "read",
        "ready",
        "real",
        "record",
        "reference",
        "remove",
        "repo",
        "report",
        "repository",
        "request",
        "require",
        "required",
        "result",
        "results",
        "return",
        "review",
        "root",
        "rule",
        "rules",
        "run",
        "running",
        "safe",
        "same",
        "save",
        "scan",
        "schema",
        "score",
        "script",
        "scripts",
        "search",
        "section",
        "see",
        "send",
        "server",
        "service",
        "session",
        "sessions",
        "set",
        "setup",
        "shared",
        "shell",
        "should",
        "show",
        "simple",
        "since",
        "single",
        "size",
        "skip",
        "small",
        "some",
        "sort",
        "source",
        "spec",
        "stack",
        "standard",
        "start",
        "state",
        "status",
        "step",
        "steps",
        "still",
        "stop",
        "store",
        "storage",
        "string",
        "style",
        "summary",
        "support",
        "sync",
        "system",
        "table",
        "target",
        "task",
        "tasks",
        "temp",
        "test",
        "tests",
        "text",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "time",
        "title",
        "todo",
        "token",
        "tokens",
        "tool",
        "tools",
        "top",
        "total",
        "track",
        "tree",
        "true",
        "try",
        "two",
        "type",
        "types",
        "under",
        "unit",
        "until",
        "update",
        "url",
        "urls",
        "usage",
        "use",
        "used",
        "user",
        "users",
        "using",
        "valid",
        "value",
        "values",
        "verify",
        "version",
        "view",
        "wait",
        "want",
        "warning",
        "way",
        "web",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "without",
        "word",
        "work",
        "workflow",
        "working",
        "workspace",
        "write",
        "written",
        "your",
        "zero",
    }
)

# Short distinctive domain terms that SHOULD be kept even if <= 3 chars or common-looking
_DISTINCTIVE_SHORT_TOKENS: frozenset[str] = frozenset(
    {
        "git",
        "bd",
        "dq",
        "ucw",
        "cpb",
        "mcp",
        "rag",
        "fts",
        "jwt",
        "api",
        "cli",
        "sql",
        "wal",
        "oom",
        "ssh",
        "npm",
        "pip",
        "uv",
        "env",
        "rg",
        "pr",
    }
)


def default_instruction_roots() -> list[Path]:
    """Return default root paths scanned for CLAUDE.md and AGENTS.md."""
    home = Path.home()
    return [
        home / ".claude" / "CLAUDE.md",
        home / "CLAUDE.md",
        home / "projects",
    ]


def _has_excluded_part(path: Path) -> bool:
    """Return True if any path segment is in the excluded directory set."""
    return any(part in EXCLUDED_DIR_NAMES for part in path.parts)


def _is_safe_instruction_file(path: Path) -> Path | None:
    """Validate path against Tier-1 EZRA isolation, exclusions, and broken symlinks.

    Returns the resolved Path if valid and safe, or None otherwise.
    """
    if is_ezra_path(str(path)) or _has_excluded_part(path):
        return None
    try:
        if not path.is_file():
            return None
        resolved = path.resolve()
    except OSError:
        return None
    if is_ezra_path(str(resolved)) or _has_excluded_part(resolved):
        return None
    return resolved


def discover_instruction_files(
    roots: list[Path] | None = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> list[Path]:
    """Discover non-EZRA CLAUDE.md and AGENTS.md files across roots.

    Default roots:
    - ~/.claude/CLAUDE.md
    - ~/CLAUDE.md
    - ~/projects (scanned up to depth 3 for CLAUDE.md and AGENTS.md)

    Strictly enforces Tier-1 EZRA isolation and skips .git, node_modules,
    .venv, .graveyard, .backups, and broken symlinks.
    """
    raw_roots = default_instruction_roots() if roots is None else roots
    discovered: list[Path] = []
    seen_resolved: set[Path] = set()

    for raw_root in raw_roots:
        root = Path(raw_root).expanduser()
        if is_ezra_path(str(root)) or _has_excluded_part(root):
            continue

        # Direct file path explicitly supplied
        try:
            is_file = root.is_file()
            is_dir = root.is_dir()
        except OSError:
            continue

        if is_file:
            resolved = _is_safe_instruction_file(root)
            if resolved is not None and resolved not in seen_resolved:
                seen_resolved.add(resolved)
                discovered.append(root)
            continue

        if not is_dir:
            continue

        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current_dir = Path(dirpath)
            if is_ezra_path(str(current_dir)) or _has_excluded_part(current_dir):
                dirnames[:] = []
                continue

            try:
                rel = current_dir.relative_to(root)
                depth = 0 if rel == Path(".") else len(rel.parts)
            except ValueError:
                depth = 0

            if depth >= max_depth:
                dirnames[:] = []
            else:
                kept_dirs: list[str] = []
                for dirname in sorted(dirnames):
                    if dirname in EXCLUDED_DIR_NAMES:
                        continue
                    child_dir = current_dir / dirname
                    if is_ezra_path(str(child_dir)):
                        continue
                    kept_dirs.append(dirname)
                dirnames[:] = kept_dirs

            for filename in sorted(filenames):
                if filename not in INSTRUCTION_FILENAMES:
                    continue
                candidate = current_dir / filename
                resolved = _is_safe_instruction_file(candidate)
                if resolved is not None and resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    discovered.append(candidate)

    discovered.sort(key=lambda p: str(p))
    return discovered


def _normalize_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _sanitize_no_em_dash(text: str) -> str:
    """Replace em dashes and en dashes in rendered outputs."""
    return text.replace("\u2014", " - ").replace("\u2013", "-")


def _make_rule_id(file_path: str, line_no: int, text: str) -> str:
    digest = hashlib.sha1(
        f"{file_path}:{line_no}:{text[:100]}".encode("utf-8", errors="replace")
    ).hexdigest()[:10]
    return f"rule-{digest}"


def detect_provenance(
    rule_text: str,
    adjacent_context: str = "",
) -> tuple[bool, list[str]]:
    """Detect latent rationale / provenance signals per arXiv:2608.11095.

    Checks both the rule itself and adjacent HTML comments or indented
    explanation lines for rationale comments, causal clauses, arXiv IDs,
    PR/issue refs, commit hashes, ISO dates, or incident references.
    """
    combined = f"{rule_text}\n{adjacent_context}".strip()
    if not combined:
        return False, []

    refs: list[str] = []
    seen: set[str] = set()

    def add_ref(ref: str) -> None:
        cleaned = _normalize_whitespace(ref)
        if not cleaned or is_ezra_path(cleaned):
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            refs.append(cleaned)

    # 1. HTML comments (inline or adjacent)
    for match in _HTML_COMMENT_RE.finditer(combined):
        body = _normalize_whitespace(match.group(1))
        if not body:
            continue
        if (
            _COMMENT_RATIONALE_PREFIX_RE.search(body)
            or _CAUSAL_CUE_RE.search(body)
            or _ARXIV_REF_RE.search(body)
            or _PR_REF_RE.search(body)
            or _COMMIT_REF_RE.search(body)
            or _DATE_REF_RE.search(body)
            or _INCIDENT_REF_RE.search(body)
            or len(body.split()) >= 3
        ):
            snippet = body if len(body) <= 90 else f"{body[:87]}..."
            add_ref(f"comment: {snippet}")

    # Strip HTML comment wrappers for structured ref scanning
    plain = _HTML_COMMENT_RE.sub(" ", combined)

    # 2. Structured external/temporal/incident evidence refs
    for match in _ARXIV_REF_RE.finditer(combined):
        add_ref(match.group(0))
    for match in _PR_REF_RE.finditer(combined):
        add_ref(match.group(0))
    for match in _COMMIT_REF_RE.finditer(combined):
        add_ref(match.group(0))
    for match in _INCIDENT_REF_RE.finditer(combined):
        add_ref(f"incident: {match.group(0)}")
    for match in _DATE_REF_RE.finditer(combined):
        add_ref(f"date: {match.group(0)}")

    # 3. Parenthetical rationale explanations
    for match in _PARENTHETICAL_RE.finditer(plain):
        inner = _normalize_whitespace(match.group(1))
        if _PAREN_RATIONALE_RE.search(inner):
            snippet = inner if len(inner) <= 80 else f"{inner[:77]}..."
            add_ref(f"paren: {snippet}")

    # 4. Causal / rationale clauses inside rule text or indented continuation
    for match in _CAUSAL_CUE_RE.finditer(plain):
        cue = _normalize_whitespace(match.group(0)).lower()
        add_ref(f"causal: {cue}")

    return bool(refs), refs


def _extract_primary_topic(rule_text: str) -> str:
    """Pick a concise topic hint from rule text for suggested provenance comments."""
    backtick = _BACKTICK_RE.search(rule_text)
    if backtick:
        candidate = _normalize_whitespace(backtick.group(1))
        if candidate and len(candidate) <= 36 and not is_ezra_path(candidate):
            return candidate
    fname = _FILENAME_RE.search(rule_text)
    if fname and not is_ezra_path(fname.group(0)):
        return fname.group(0)
    ident = _TECH_IDENT_RE.search(rule_text)
    if ident and not is_ezra_path(ident.group(0)):
        return ident.group(0)
    return ""


def build_suggested_comment(rule_text: str, section: str = "") -> str:
    """Generate a concrete <!-- why: ... --> provenance comment for an unprovenanced rule."""
    topic = _extract_primary_topic(rule_text)
    if _CRITICAL_GUARDRAIL_RE.search(rule_text):
        if topic:
            comment = (
                f"<!-- why: document failing session, error, or PR rationale "
                f"behind {topic} guardrail before keeping -->"
            )
        else:
            comment = (
                "<!-- why: document failing session, incident, or PR rationale "
                "this guardrail prevents before keeping -->"
            )
    elif topic:
        comment = (
            f"<!-- why: link failing session/error/PR rationale for {topic} "
            f"before keeping -->"
        )
    elif section and section != "Root" and not is_ezra_path(section):
        leaf = section.split(" > ")[-1][:40]
        comment = (
            f"<!-- why: link failing session/error/PR rationale for {leaf} "
            f"before keeping -->"
        )
    else:
        comment = "<!-- why: link failing session/error/PR rationale before keeping -->"
    return _sanitize_no_em_dash(comment)


def _is_verbose_boilerplate(text: str) -> bool:
    """Identify low-density boilerplate prose lacking specific technical directives."""
    lower = text.lower()
    if any(phrase in lower for phrase in _BOILERPLATE_PHRASES):
        return True
    tokens = estimate_tokens(text)
    if tokens >= 45 and not _CRITICAL_GUARDRAIL_RE.search(text):
        has_code = "`" in text or bool(_FILENAME_RE.search(text))
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        if not has_code and len(sentences) >= 2:
            return True
    return False


def _initial_status(
    text: str,
    tokens: int,
    has_provenance: bool,
    telemetry_hits: int = 0,
) -> str:
    """Classify a non-duplicate rule according to the Anti-Rot taxonomy."""
    if has_provenance:
        if tokens >= 120 and telemetry_hits == 0 and _is_verbose_boilerplate(text):
            return "BLOAT_CANDIDATE"
        return "ACTIVE_GROUNDED"

    if tokens >= BLOAT_RULE_TOKEN_THRESHOLD or (
        telemetry_hits == 0 and _is_verbose_boilerplate(text)
    ):
        return "BLOAT_CANDIDATE"
    if telemetry_hits > 0 or _CRITICAL_GUARDRAIL_RE.search(text):
        return "ACTIVE_UNPROVENANCED"
    return "STALE_ORPHAN"


def _consume_html_comment(lines: list[str], start_idx: int) -> tuple[str, int]:
    """Consume a single-line or multi-line HTML comment starting at start_idx."""
    buf: list[str] = []
    idx = start_idx
    while idx < len(lines):
        line = lines[idx]
        buf.append(line)
        idx += 1
        if "-->" in line:
            break
    return "\n".join(buf), idx


def _format_section(heading_stack: dict[int, str]) -> str:
    if not heading_stack:
        return "Root"
    return " > ".join(heading_stack[lvl] for lvl in sorted(heading_stack))


def _is_actionable_paragraph(text: str) -> bool:
    """Determine whether a non-list paragraph should be audited as an instruction rule."""
    stripped = text.strip()
    if not stripped or len(stripped) < 15:
        return False
    if _BADGE_OR_LINK_ONLY_RE.match(stripped):
        return False
    # Skip short colon-terminated intro labels before code blocks (e.g. "Example:")
    if stripped.endswith(":") and len(stripped.split()) < 6 and not _ACTIONABLE_KEYWORD_RE.search(stripped):
        return False
    if _BOLD_DIRECTIVE_RE.search(stripped):
        return True
    if _ACTIONABLE_KEYWORD_RE.search(stripped):
        return True
    if len(stripped) >= 35:
        return True
    return False


def parse_rules(file_path: Path) -> list[RuleRecord]:
    """Parse actionable rules and provenance signals from a Markdown instruction file.

    Tracks markdown headings (#, ##, ###, ####) as section, skips fenced code
    blocks and YAML frontmatter, extracts bullet/numbered items, bold directives,
    imperative sentences, and rule paragraphs, and attaches adjacent HTML
    comments or indented rationale lines for provenance detection.
    """
    path = Path(file_path)
    resolved = _is_safe_instruction_file(path)
    if resolved is None:
        return []

    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    lines = raw_text.splitlines()
    n = len(lines)
    idx = 0

    # Skip YAML frontmatter if present at top of file
    if n >= 2 and lines[0].strip() == "---":
        for end_idx in range(1, n):
            if lines[end_idx].strip() == "---":
                idx = end_idx + 1
                break

    heading_stack: dict[int, str] = {}
    in_fence = False
    fence_char = ""
    fence_len = 0
    pending_comments: list[str] = []
    rules: list[RuleRecord] = []
    file_path_str = str(path)

    def emit_rule(line_no: int, text: str, adjacent_parts: list[str]) -> None:
        section = _format_section(heading_stack)
        cleaned_text = _normalize_whitespace(text)
        if not cleaned_text:
            return
        # Tier-1 EZRA isolation on rule content and section
        if is_ezra_path(cleaned_text) or is_ezra_path(section):
            return
        adjacent_context = "\n".join(
            part for part in adjacent_parts if part and not is_ezra_path(part)
        )
        has_prov, prov_refs = detect_provenance(cleaned_text, adjacent_context)
        tokens = estimate_tokens(cleaned_text)
        suggested = "" if has_prov else build_suggested_comment(cleaned_text, section)
        status = _initial_status(cleaned_text, tokens, has_prov, telemetry_hits=0)
        rules.append(
            RuleRecord(
                rule_id=_make_rule_id(file_path_str, line_no, cleaned_text),
                file_path=file_path_str,
                line_no=line_no,
                section=section,
                text=cleaned_text,
                tokens=tokens,
                has_provenance=has_prov,
                provenance_refs=prov_refs,
                telemetry_hits=0,
                status=status,
                duplicate_of=None,
                suggested_comment=suggested,
            )
        )

    def collect_trailing_comments(
        next_idx: int,
        base_indent: int,
    ) -> tuple[list[str], int]:
        """Collect HTML comments immediately following a rule when they belong to it."""
        collected: list[str] = []
        cursor = next_idx
        while cursor < n:
            line = lines[cursor]
            m_comment = _STANDALONE_COMMENT_START_RE.match(line)
            if not m_comment:
                break
            comment_indent = len(m_comment.group(1))
            comment_block, after_comment = _consume_html_comment(lines, cursor)
            # Comment belongs to preceding rule if indented under it OR followed
            # by blank line / heading / fence / EOF / another comment.
            belongs_above = comment_indent > base_indent
            if not belongs_above:
                if after_comment >= n:
                    belongs_above = True
                else:
                    peek = lines[after_comment]
                    if (
                        not peek.strip()
                        or _HEADING_RE.match(peek)
                        or _FENCE_RE.match(peek)
                        or _HR_RE.match(peek)
                    ):
                        belongs_above = True
            if belongs_above:
                collected.append(comment_block)
                cursor = after_comment
            else:
                # Leave this comment as pending_comments for the rule below it
                break
        return collected, cursor

    while idx < n:
        line = lines[idx]
        stripped = line.strip()

        # Fenced code block tracking
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0
            pending_comments.clear()
            idx += 1
            continue

        if in_fence:
            idx += 1
            continue

        # Blank line resets pending above-rule comments
        if not stripped:
            pending_comments.clear()
            idx += 1
            continue

        # Horizontal rules
        if _HR_RE.match(line):
            pending_comments.clear()
            idx += 1
            continue

        # Standalone HTML comments
        if _STANDALONE_COMMENT_START_RE.match(line):
            comment_block, idx = _consume_html_comment(lines, idx)
            pending_comments.append(comment_block)
            continue

        # Markdown headings (#, ##, ###, ####)
        heading_match = _HEADING_RE.match(line)
        if heading_match:
            level = len(heading_match.group(1))
            title = _normalize_whitespace(heading_match.group(2))
            for existing_lvl in list(heading_stack):
                if existing_lvl >= level:
                    del heading_stack[existing_lvl]
            heading_stack[level] = title
            pending_comments.clear()
            idx += 1
            continue

        # Markdown tables: skip separator rows and plain lookup rows unless explicit directive
        if stripped.startswith("|") or _TABLE_SEP_RE.match(line):
            if not _TABLE_SEP_RE.match(line) and _CRITICAL_GUARDRAIL_RE.search(stripped):
                cells = [c.strip() for c in stripped.strip("|").split("|") if c.strip()]
                row_text = " | ".join(cells)
                emit_rule(idx + 1, row_text, list(pending_comments))
            pending_comments.clear()
            idx += 1
            continue

        # Bullet / numbered list items
        list_match = _LIST_ITEM_RE.match(line)
        if list_match:
            base_indent = len(list_match.group(1))
            start_line_no = idx + 1
            item_parts = [list_match.group(2).strip()]
            adjacent = list(pending_comments)
            pending_comments.clear()
            idx += 1

            # Consume indented continuation lines, indented HTML comments, and indented rationale lines
            while idx < n:
                nxt = lines[idx]
                nxt_stripped = nxt.strip()
                if not nxt_stripped:
                    break
                if _FENCE_RE.match(nxt) or _HEADING_RE.match(nxt) or _HR_RE.match(nxt):
                    break

                nxt_indent = len(nxt) - len(nxt.lstrip(" "))
                if _STANDALONE_COMMENT_START_RE.match(nxt):
                    if nxt_indent > base_indent:
                        cblock, idx = _consume_html_comment(lines, idx)
                        adjacent.append(cblock)
                        continue
                    break

                sub_list = _LIST_ITEM_RE.match(nxt)
                if sub_list:
                    sub_indent = len(sub_list.group(1))
                    sub_body = sub_list.group(2).strip()
                    # If indented sub-bullet is purely a rationale note (e.g. "- why: ..." or "- because ..."),
                    # attach as provenance context to parent item and consume it.
                    if sub_indent > base_indent and (
                        _COMMENT_RATIONALE_PREFIX_RE.search(sub_body)
                        or re.match(r"^(?:because|since|fixes|prevents|rationale|why)\b", sub_body, re.IGNORECASE)
                    ):
                        adjacent.append(sub_body)
                        idx += 1
                        continue
                    break

                if nxt_indent > base_indent:
                    item_parts.append(nxt_stripped)
                    adjacent.append(nxt_stripped)
                    idx += 1
                    continue
                break

            trailing, idx = collect_trailing_comments(idx, base_indent)
            adjacent.extend(trailing)
            full_item = " ".join(item_parts)
            if len(full_item) >= 8:
                emit_rule(start_line_no, full_item, adjacent)
            continue

        # Blockquotes or regular paragraphs
        start_line_no = idx + 1
        base_indent = len(line) - len(line.lstrip(" "))
        para_parts: list[str] = []
        adjacent = list(pending_comments)
        pending_comments.clear()

        while idx < n:
            cur = lines[idx]
            cur_stripped = cur.strip()
            if not cur_stripped:
                break
            if (
                _FENCE_RE.match(cur)
                or _HEADING_RE.match(cur)
                or _HR_RE.match(cur)
                or _LIST_ITEM_RE.match(cur)
                or _STANDALONE_COMMENT_START_RE.match(cur)
                or cur_stripped.startswith("|")
            ):
                break
            if cur_stripped.startswith(">"):
                cur_stripped = cur_stripped.lstrip(">").strip()
            if cur_stripped:
                para_parts.append(cur_stripped)
            idx += 1

        trailing, idx = collect_trailing_comments(idx, base_indent)
        adjacent.extend(trailing)
        para_text = " ".join(para_parts)
        if _is_actionable_paragraph(para_text):
            emit_rule(start_line_no, para_text, adjacent)

    return rules


def _extract_domain_tokens(text: str) -> set[str]:
    """Extract distinctive technical/domain tokens for telemetry cross-referencing."""
    if not text or is_ezra_path(text):
        return set()

    tokens: set[str] = set()

    # 1. Backticked snippets (commands, filenames, identifiers, tool names)
    for m in _BACKTICK_RE.finditer(text):
        snippet = m.group(1).strip()
        if not snippet or is_ezra_path(snippet):
            continue
        low = snippet.lower()
        if len(low) <= 40 and " " not in low and low not in _TELEMETRY_STOPWORDS:
            tokens.add(low)
        for part in re.findall(r"[a-z0-9_.-]+", low):
            if part in _DISTINCTIVE_SHORT_TOKENS or (
                len(part) >= 4 and part not in _TELEMETRY_STOPWORDS
            ):
                tokens.add(part)

    # 2. Filenames with extensions (e.g. wiring_audit.py, antigravity.db, pyproject.toml)
    for m in _FILENAME_RE.finditer(text):
        fname = m.group(0).lower()
        tokens.add(fname)
        stem = fname.rsplit(".", 1)[0]
        if stem in _DISTINCTIVE_SHORT_TOKENS or (
            len(stem) >= 4 and stem not in _TELEMETRY_STOPWORDS
        ):
            tokens.add(stem)

    # 3. snake_case and kebab-case technical identifiers
    for m in _TECH_IDENT_RE.finditer(text):
        ident = m.group(0).lower()
        if ident not in _TELEMETRY_STOPWORDS:
            tokens.add(ident)
        for sub in re.split(r"[_-]+", ident):
            if sub in _DISTINCTIVE_SHORT_TOKENS or (
                len(sub) >= 4 and sub not in _TELEMETRY_STOPWORDS
            ):
                tokens.add(sub)

    # 4. CamelCase identifiers (e.g. ImportError, ToolSearch, WebFetch)
    for m in _CAMEL_CASE_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        if low not in _TELEMETRY_STOPWORDS:
            tokens.add(low)
        for sub in _CAMEL_SPLIT_RE.findall(raw):
            sub_low = sub.lower()
            if sub_low in _DISTINCTIVE_SHORT_TOKENS or (
                len(sub_low) >= 4 and sub_low not in _TELEMETRY_STOPWORDS
            ):
                tokens.add(sub_low)

    # 5. Standalone distinctive tokens
    for word in _ALNUM_TOKEN_RE.findall(text.lower()):
        if word in _DISTINCTIVE_SHORT_TOKENS or (
            len(word) >= 4 and word not in _TELEMETRY_STOPWORDS
        ):
            tokens.add(word)

    return tokens


def _load_telemetry_index(db_path: Path) -> tuple[dict[str, int], set[str]]:
    """Load read-only telemetry domain weights from antigravity.db.

    Returns (token_weights, exact_case_tools):
    - token_weights: lowercase distinctive domain token -> weight (1..3)
    - exact_case_tools: tool names that are generic words when lowercase (e.g. Read, Edit)
      so we only match them when capitalized or backticked in a rule.
    """
    weights: dict[str, int] = {}
    exact_case_tools: set[str] = set()

    if not Path(db_path).exists():
        return weights, exact_case_tools

    def bump(token: str, weight: int) -> None:
        tok = token.strip().lower()
        if not tok or is_ezra_path(tok):
            return
        if tok not in _DISTINCTIVE_SHORT_TOKENS and (
            len(tok) < 4 or tok in _TELEMETRY_STOPWORDS
        ):
            return
        if weights.get(tok, 0) < weight:
            weights[tok] = weight

    conn: sqlite3.Connection | None = None
    try:
        conn = open_antigravity_ro(Path(db_path))
        cur = conn.cursor()

        # 1. error_patterns: highest weight for recurring error types and context tokens
        try:
            rows = cur.execute(
                "SELECT error_type, context, occurrences "
                "FROM error_patterns ORDER BY occurrences DESC LIMIT 100"
            ).fetchall()
            for error_type, context, occurrences in rows:
                et_str = str(error_type or "").strip()
                ctx_str = str(context or "").strip()
                if is_ezra_path(et_str) or is_ezra_path(ctx_str):
                    continue
                weight = 3 if (occurrences or 0) >= 10 else 2
                if et_str:
                    bump(et_str, weight)
                    for sub in re.split(r"[^a-zA-Z0-9]+", et_str):
                        bump(sub, weight)
                for tok in _extract_domain_tokens(ctx_str[:600]):
                    bump(tok, 1)
        except sqlite3.Error:
            pass

        # 2. tool_events: distinct tool names and recent file basenames
        try:
            tool_rows = cur.execute(
                "SELECT tool, COUNT(*) FROM tool_events "
                "WHERE tool IS NOT NULL GROUP BY tool ORDER BY COUNT(*) DESC LIMIT 200"
            ).fetchall()
            for tool_name, _cnt in tool_rows:
                tstr = str(tool_name or "").strip()
                if not tstr or is_ezra_path(tstr):
                    continue
                tlow = tstr.lower()
                if tlow in _TELEMETRY_STOPWORDS:
                    # Generic English verb tool names (Read, Edit, Write, Task)
                    if tstr[0].isupper():
                        exact_case_tools.add(tstr)
                else:
                    bump(tlow, 2)
                    # Extract MCP server / sub-tool segments (e.g. mcp__playwright__click)
                    for seg in re.split(r"__+", tlow):
                        if seg and seg != "mcp":
                            bump(seg, 2)
                            for part in re.split(r"[_-]+", seg):
                                bump(part, 1)
        except sqlite3.Error:
            pass

        try:
            fp_rows = cur.execute(
                "SELECT DISTINCT file_path FROM tool_events "
                "WHERE file_path IS NOT NULL ORDER BY id DESC LIMIT 500"
            ).fetchall()
            for (fp,) in fp_rows:
                fp_str = str(fp or "").strip()
                if not fp_str or is_ezra_path(fp_str):
                    continue
                p = Path(fp_str)
                if p.name:
                    bump(p.name, 2)
                if p.stem:
                    bump(p.stem, 1)
        except sqlite3.Error:
            pass

        # 3. findings: sample domain keywords & project slugs
        try:
            find_rows = cur.execute(
                "SELECT content, type, project FROM findings "
                "ORDER BY rowid DESC LIMIT 500"
            ).fetchall()
            for content, _ftype, project in find_rows:
                cstr = str(content or "").strip()
                pstr = str(project or "").strip()
                if is_ezra_path(cstr) or is_ezra_path(pstr):
                    continue
                if pstr and pstr.lower() != "chatgpt-import":
                    bump(pstr, 2)
                    for sub in re.split(r"[_-]+", pstr):
                        bump(sub, 1)
                for tok in _extract_domain_tokens(cstr[:400]):
                    bump(tok, 1)
        except sqlite3.Error:
            pass
    except (sqlite3.Error, OSError):
        return weights, exact_case_tools
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    return weights, exact_case_tools


def cross_reference_telemetry(
    rules: list[RuleRecord],
    db_path: Path = ANTIGRAVITY_DB,
) -> None:
    """Cross-reference extracted rules against local antigravity.db telemetry (RO).

    Populates `rule.telemetry_hits` in place by matching distinctive domain tokens
    (error types, tool names, filenames, and module/finding identifiers).
    Gracefully leaves `telemetry_hits = 0` when the database is missing or empty.
    """
    if not rules:
        return

    token_weights, exact_case_tools = _load_telemetry_index(Path(db_path))
    if not token_weights and not exact_case_tools:
        for rule in rules:
            rule.telemetry_hits = 0
        return

    for rule in rules:
        rule_tokens = _extract_domain_tokens(rule.text)
        hits = 0
        for tok in rule_tokens:
            weight = token_weights.get(tok, 0)
            if weight:
                hits += weight

        # Match case-sensitive generic-word tool names (e.g. `Read`, `Edit`, `Write`)
        if exact_case_tools:
            for tool_name in exact_case_tools:
                if f"`{tool_name}`" in rule.text or re.search(
                    rf"\b{re.escape(tool_name)}\b", rule.text
                ):
                    hits += 1

        rule.telemetry_hits = hits


def _normalized_rule_tokens(text: str) -> list[str]:
    """Normalize rule text into lowercase alphanumeric tokens, ignoring HTML comments."""
    no_comments = _HTML_COMMENT_RE.sub(" ", text)
    return _ALNUM_TOKEN_RE.findall(no_comments.lower())


def detect_duplicates(
    rules: list[RuleRecord],
    jaccard_threshold: float = DUPLICATE_JACCARD_THRESHOLD,
) -> None:
    """Detect exact and high-Jaccard (>= 0.72) duplicate rules across and within files.

    Marks secondary occurrences with status="DUPLICATE" and duplicate_of=<primary rule_id>.
    """
    exact_primary: dict[tuple[str, ...], str] = {}
    primaries: list[tuple[str, frozenset[str], int]] = []

    for rule in rules:
        tokens = _normalized_rule_tokens(rule.text)
        if len(tokens) < 3:
            continue

        key = tuple(tokens)
        if key in exact_primary:
            rule.status = "DUPLICATE"
            rule.duplicate_of = exact_primary[key]
            continue

        tok_set = frozenset(tokens)
        tok_len = len(tok_set)
        matched_primary: str | None = None

        for primary_id, primary_set, primary_len in primaries:
            # Exact upper bound on Jaccard similarity from set sizes
            hi = max(tok_len, primary_len)
            lo = min(tok_len, primary_len)
            if hi == 0 or (lo / hi) < jaccard_threshold:
                continue
            inter = len(tok_set & primary_set)
            if inter == 0:
                continue
            union = tok_len + primary_len - inter
            if (inter / union) >= jaccard_threshold:
                matched_primary = primary_id
                break

        if matched_primary is not None:
            rule.status = "DUPLICATE"
            rule.duplicate_of = matched_primary
        else:
            exact_primary[key] = rule.rule_id
            primaries.append((rule.rule_id, tok_set, tok_len))


def classify_rules(rules: list[RuleRecord]) -> None:
    """Classify all non-duplicate rules using provenance, telemetry, and token size."""
    for rule in rules:
        if rule.status == "DUPLICATE":
            continue
        rule.status = _initial_status(
            text=rule.text,
            tokens=rule.tokens,
            has_provenance=rule.has_provenance,
            telemetry_hits=rule.telemetry_hits,
        )


def compute_file_risk_score(total_tokens: int, rules: list[RuleRecord]) -> float:
    """Compute per-file Catastrophic Remembering Risk Score (0.0 to 100.0).

    Components:
    - Size vs 1500-token lean threshold: up to 35 pts
    - Fraction of rules lacking provenance: up to 35 pts
    - Duplicate rule ratio: up to 15 pts
    - Stale + bloat rule ratio: up to 15 pts
    """
    if total_tokens <= LEAN_TOKEN_THRESHOLD:
        size_score = min(10.0, (max(0, total_tokens) / float(LEAN_TOKEN_THRESHOLD)) * 10.0)
    else:
        excess = total_tokens - LEAN_TOKEN_THRESHOLD
        size_score = 10.0 + min(25.0, (excess / 3000.0) * 25.0)

    rule_count = len(rules)
    if rule_count == 0:
        return round(min(100.0, max(0.0, size_score)), 1)

    unprovenanced = sum(1 for r in rules if not r.has_provenance)
    duplicates = sum(1 for r in rules if r.status == "DUPLICATE")
    stale_or_bloat = sum(
        1 for r in rules if r.status in ("STALE_ORPHAN", "BLOAT_CANDIDATE")
    )

    prov_score = (unprovenanced / rule_count) * 35.0
    dup_score = (duplicates / rule_count) * 15.0
    rot_score = (stale_or_bloat / rule_count) * 15.0

    total = size_score + prov_score + dup_score + rot_score
    return round(min(100.0, max(0.0, total)), 1)


def write_candidate_diff(report: RotAuditReport, out_dir: Path) -> Path:
    """Write a non-destructive Markdown candidate patch file (`pruned_candidates.md`).

    NEVER modifies live CLAUDE.md or AGENTS.md files and NEVER proposes deleting
    any ACTIVE_GROUNDED rule.
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "pruned_candidates.md"

    # Defensive guard: refuse to write over any scanned live instruction file
    scanned_resolved: set[Path] = set()
    for fsummary in report.files:
        try:
            scanned_resolved.add(Path(fsummary.file_path).resolve())
        except OSError:
            pass
    if out_path.resolve() in scanned_resolved:
        raise ValueError(
            f"Refusing to overwrite live instruction file: {out_path}"
        )

    all_rules: list[RuleRecord] = [
        rule for fsummary in report.files for rule in fsummary.rules
    ]
    rule_by_id: dict[str, RuleRecord] = {r.rule_id: r for r in all_rules}

    duplicates = [r for r in all_rules if r.status == "DUPLICATE"]
    bloat = [r for r in all_rules if r.status == "BLOAT_CANDIDATE"]
    active_unprov = [r for r in all_rules if r.status == "ACTIVE_UNPROVENANCED"]
    stale = [r for r in all_rules if r.status == "STALE_ORPHAN"]
    grounded = [r for r in all_rules if r.status == "ACTIVE_GROUNDED"]

    dup_tokens = sum(r.tokens for r in duplicates)
    bloat_tokens = sum(r.tokens for r in bloat)
    stale_tokens = sum(r.tokens for r in stale)

    lines: list[str] = [
        "# Candidate Pruning and Provenance Patch (Non-Destructive)",
        "",
        "> Generated by Sovereign Meta-Harness Compiler (Anti-Rot Auditor). "
        "Live `CLAUDE.md` and `AGENTS.md` files are NEVER edited automatically.",
        "> Research basis: arXiv:2608.11095 (\"Why Does CLAUDE.md Keep Growing?\", "
        "Chakrabarti 2026), showing up to 99.3% bloat reduction via explicit "
        "latent rationale comments (`<!-- why: ... -->`).",
        "",
        "## Audit Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Scanned instruction files | {report.scanned_files} |",
        f"| Total instruction tokens | {report.total_tokens:,} |",
        f"| Total extracted rules | {report.total_rules:,} |",
        f"| Provenance coverage | {report.provenance_coverage_pct:.1f}% |",
        f"| Duplicate rules (safe to prune) | {report.duplicate_rules} |",
        f"| Estimated prunable tokens | {report.estimated_prunable_tokens:,} ({report.prunable_pct:.1f}%) |",
        f"| Overall Catastrophic Risk Score | {report.overall_risk_score:.1f} / 100 |",
        f"| Protected ACTIVE_GROUNDED rules | {len(grounded)} (0 proposed for deletion) |",
        "",
        "## 1. Duplicate Rules Safe to Remove",
        "",
    ]

    if not duplicates:
        lines.append("No duplicate rules detected across scanned files.")
        lines.append("")
    else:
        for rule in duplicates:
            primary = rule_by_id.get(rule.duplicate_of or "")
            primary_ref = (
                f"{primary.file_path}:{primary.line_no} ({primary.rule_id})"
                if primary is not None
                else (rule.duplicate_of or "primary")
            )
            rule_snippet = _sanitize_no_em_dash(rule.text)
            lines.extend(
                [
                    f"### `{rule.file_path}` (line {rule.line_no}, section: `{_sanitize_no_em_dash(rule.section)}`)",
                    "",
                    "```diff",
                    f"--- a/{rule.file_path}",
                    f"+++ b/{rule.file_path}",
                    f"@@ line {rule.line_no} | DUPLICATE of {primary_ref} | saves ~{rule.tokens} tokens @@",
                    f"- {rule_snippet}",
                    "```",
                    "",
                ]
            )

    lines.extend(
        [
            "## 2. Bloated and Unprovenanced Rules (Suggested Rationale Comments)",
            "",
            "Adding `<!-- why: ... -->` comments preserves latent rationale across "
            "future edits and prevents catastrophic remembering bloat (arXiv:2608.11095: "
            "99.3% bloat reduction via rationale comments).",
            "",
        ]
    )

    comment_targets = bloat + active_unprov
    if not comment_targets:
        lines.append("All active and long rules already carry provenance rationale.")
        lines.append("")
    else:
        for rule in comment_targets:
            comment = _sanitize_no_em_dash(
                rule.suggested_comment or build_suggested_comment(rule.text, rule.section)
            )
            rule_snippet = _sanitize_no_em_dash(rule.text)
            lines.extend(
                [
                    f"### `{rule.file_path}` (line {rule.line_no}, status: `{rule.status}`, ~{rule.tokens} tokens)",
                    "",
                    "```diff",
                    f"--- a/{rule.file_path}",
                    f"+++ b/{rule.file_path}",
                    f"@@ line {rule.line_no} | section: {_sanitize_no_em_dash(rule.section)} | telemetry_hits={rule.telemetry_hits} @@",
                    f"+ {comment}",
                    f"  {rule_snippet}",
                    "```",
                    "",
                ]
            )

    lines.extend(
        [
            "## 3. Stale Orphan Rules (Review to Prune or Document Rationale)",
            "",
        ]
    )

    if not stale:
        lines.append("No stale orphan rules detected.")
        lines.append("")
    else:
        for rule in stale:
            comment = _sanitize_no_em_dash(
                rule.suggested_comment or build_suggested_comment(rule.text, rule.section)
            )
            rule_snippet = _sanitize_no_em_dash(rule.text)
            lines.extend(
                [
                    f"### `{rule.file_path}` (line {rule.line_no}, ~{rule.tokens} tokens, 0 telemetry hits)",
                    "",
                    "```diff",
                    f"--- a/{rule.file_path}",
                    f"+++ b/{rule.file_path}",
                    f"@@ line {rule.line_no} | STALE_ORPHAN | remove if obsolete or add rationale @@",
                    f"- {rule_snippet}",
                    f"+ {comment}",
                    "```",
                    "",
                ]
            )

    lines.extend(
        [
            "## 4. Estimated Token Savings",
            "",
            "| Category | Rule Count | Estimated Tokens | Action |",
            "| --- | ---: | ---: | --- |",
            f"| `DUPLICATE` | {len(duplicates)} | {dup_tokens:,} | Safe to remove (canonical copy preserved) |",
            f"| `BLOAT_CANDIDATE` | {len(bloat)} | {bloat_tokens:,} | Condense and inject `<!-- why: ... -->` |",
            f"| `STALE_ORPHAN` | {len(stale)} | {stale_tokens:,} | Prune if obsolete or attach rationale |",
            f"| `ACTIVE_UNPROVENANCED` | {len(active_unprov)} | {sum(r.tokens for r in active_unprov):,} | Keep and inject `<!-- why: ... -->` |",
            f"| `ACTIVE_GROUNDED` | {len(grounded)} | {sum(r.tokens for r in grounded):,} | Protected (never proposed for removal) |",
            "",
            f"- **Total estimated prunable tokens**: `{report.estimated_prunable_tokens:,}` "
            f"of `{report.total_tokens:,}` total tokens (`{report.prunable_pct:.1f}%`).",
            "- **Projected anti-rot trajectory**: per arXiv:2608.11095 (Chakrabarti 2026), "
            "attaching latent rationale comments achieves up to **99.3% bloat reduction** "
            "over iterative instruction updates by letting agents safely retire obsolete rules.",
            "",
        ]
    )

    content = _sanitize_no_em_dash("\n".join(lines))
    out_path.write_text(content, encoding="utf-8")
    return out_path


def run_rot_audit(
    paths: list[Path] | None = None,
    db_path: Path = ANTIGRAVITY_DB,
    out_dir: Path | None = None,
) -> RotAuditReport:
    """Run the full Catastrophic Remembering Anti-Rot Audit.

    1. Discovers non-EZRA CLAUDE.md and AGENTS.md files.
    2. Parses actionable rules and detects latent provenance rationale.
    3. Cross-references rules read-only against antigravity.db telemetry.
    4. Detects exact + high-Jaccard (>= 0.72) duplicates and classifies status.
    5. Computes per-file Catastrophic Risk Scores and overall RotAuditReport.
    6. Optionally writes a non-destructive candidate patch (`pruned_candidates.md`).
    """
    discovered = discover_instruction_files(paths)

    file_meta: list[tuple[Path, int, int, list[RuleRecord]]] = []
    all_rules: list[RuleRecord] = []

    for file_path in discovered:
        try:
            raw_text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        total_lines = len(raw_text.splitlines())
        total_tokens = estimate_tokens(raw_text) if raw_text.strip() else 0
        rules = parse_rules(file_path)
        file_meta.append((file_path, total_lines, total_tokens, rules))
        all_rules.extend(rules)

    cross_reference_telemetry(all_rules, db_path=Path(db_path))
    detect_duplicates(all_rules, jaccard_threshold=DUPLICATE_JACCARD_THRESHOLD)
    classify_rules(all_rules)

    file_summaries: list[FileRotSummary] = []
    for file_path, total_lines, total_tokens, rules in file_meta:
        rule_count = len(rules)
        prov_count = sum(1 for r in rules if r.has_provenance)
        prov_pct = round(100.0 * prov_count / rule_count, 1) if rule_count > 0 else 0.0
        bloat_tokens = sum(
            r.tokens
            for r in rules
            if r.status in ("DUPLICATE", "BLOAT_CANDIDATE", "STALE_ORPHAN")
        )
        if total_tokens > 0:
            bloat_tokens = min(bloat_tokens, total_tokens)
        duplicate_count = sum(1 for r in rules if r.status == "DUPLICATE")
        stale_count = sum(1 for r in rules if r.status == "STALE_ORPHAN")
        risk = compute_file_risk_score(total_tokens, rules)

        file_summaries.append(
            FileRotSummary(
                file_path=str(file_path),
                total_lines=total_lines,
                total_tokens=total_tokens,
                rule_count=rule_count,
                provenance_coverage_pct=prov_pct,
                bloat_tokens=bloat_tokens,
                duplicate_count=duplicate_count,
                stale_count=stale_count,
                catastrophic_risk_score=risk,
                rules=rules,
            )
        )

    file_summaries.sort(
        key=lambda f: (-f.catastrophic_risk_score, -f.total_tokens, f.file_path)
    )

    scanned_files = len(file_summaries)
    total_rules = len(all_rules)
    total_tokens = sum(f.total_tokens for f in file_summaries)
    total_prov = sum(1 for r in all_rules if r.has_provenance)
    overall_prov_pct = (
        round(100.0 * total_prov / total_rules, 1) if total_rules > 0 else 0.0
    )
    prunable_tokens = sum(
        r.tokens
        for r in all_rules
        if r.status in ("DUPLICATE", "BLOAT_CANDIDATE", "STALE_ORPHAN")
    )
    if total_tokens > 0:
        prunable_tokens = min(prunable_tokens, total_tokens)
    prunable_pct = (
        round(100.0 * prunable_tokens / total_tokens, 1) if total_tokens > 0 else 0.0
    )
    duplicate_rules = sum(1 for r in all_rules if r.status == "DUPLICATE")

    if scanned_files == 0:
        overall_risk = 0.0
    elif total_tokens > 0:
        weighted = sum(
            f.catastrophic_risk_score * f.total_tokens for f in file_summaries
        )
        overall_risk = round(weighted / total_tokens, 1)
    else:
        overall_risk = round(
            sum(f.catastrophic_risk_score for f in file_summaries) / scanned_files, 1
        )

    report = RotAuditReport(
        scanned_files=scanned_files,
        total_rules=total_rules,
        total_tokens=total_tokens,
        provenance_coverage_pct=overall_prov_pct,
        estimated_prunable_tokens=prunable_tokens,
        prunable_pct=prunable_pct,
        duplicate_rules=duplicate_rules,
        overall_risk_score=overall_risk,
        files=file_summaries,
        candidate_diff_path=None,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )

    if out_dir is not None:
        diff_path = write_candidate_diff(report, Path(out_dir))
        report.candidate_diff_path = str(diff_path)

    return report
