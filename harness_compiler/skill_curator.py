"""SkillOS Cross-Backbone Skill Curator (arXiv:2605.06614).

Audits local Agent Skills (`~/.agents/skills/*/SKILL.md`) and slash commands
(`~/.claude/commands/*.md`) for cross-backbone Markdown portability, vendor lock,
token bloat, semantic overlap, and local telemetry usage. Strictly enforces
Tier-1 EZRA/Adecco isolation and read-only access to antigravity.db.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import sqlite3
from typing import Iterable

from .models import (
    VALID_SKILL_ACTIONS,
    SkillAuditEntry,
    SkillCurationReport,
    estimate_tokens,
    is_ezra_path,
    utc_now_iso,
)
from .store import ANTIGRAVITY_DB, open_antigravity_ro

DEFAULT_SKILL_DIRS: list[Path] = [
    Path.home() / ".agents" / "skills",
    Path.home() / ".claude" / "commands",
]

# Vendor-lock detection specifications: (signal_label, compiled_pattern)
CLAUDE_LOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("~/.claude/", re.compile(r"~/\.claude/", re.IGNORECASE)),
    ("CLAUDE.md", re.compile(r"\bCLAUDE\.md\b")),
    ("claude-in-chrome", re.compile(r"claude-in-chrome", re.IGNORECASE)),
    ("mcp__claude", re.compile(r"mcp__claude", re.IGNORECASE)),
    ("TodoWrite", re.compile(r"\bTodoWrite\b")),
    ("ExitPlanMode", re.compile(r"\bExitPlanMode\b")),
)

ANTIGRAVITY_LOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("invoke_subagent", re.compile(r"\binvoke_subagent\b")),
    ("update_steps", re.compile(r"\bupdate_steps\b")),
    ("ask_question", re.compile(r"\bask_question\b")),
)

UNIVERSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"```(?:bash|sh|zsh|shell)\b", re.IGNORECASE),
    re.compile(r"\b(?:python3|npx|curl|git|jq)\s+", re.IGNORECASE),
    re.compile(r"--help\b"),
    re.compile(r"\b(?:mcp\s+server|model\s+context\s+protocol)\b", re.IGNORECASE),
)

CLAUDE_PENALTY_PER_SIGNAL: float = 12.0
CLAUDE_PENALTY_CAP: float = 48.0
ANTIGRAVITY_PENALTY_PER_SIGNAL: float = 10.0
ANTIGRAVITY_PENALTY_CAP: float = 30.0
MISSING_FRONTMATTER_PENALTY: float = 15.0
SEVERE_BLOAT_TOKENS: int = 2500
SEVERE_BLOAT_PENALTY: float = 15.0
MODERATE_BLOAT_TOKENS: int = 1500
MODERATE_BLOAT_PENALTY: float = 8.0
STUB_MIN_TOKENS: int = 30
UNIVERSAL_PORTABILITY_BONUS: float = 5.0
PORTABILIZE_THRESHOLD: float = 75.0

OVERLAP_JACCARD_THRESHOLD: float = 0.45
PREFIX_OVERLAP_JACCARD_THRESHOLD: float = 0.25

_FRONTMATTER_RE = re.compile(
    r"^\ufeff?---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)",
    re.DOTALL,
)
_YAML_KEY_RE = re.compile(r"^([A-Za-z0-9_-]+)[ \t]*:[ \t]*(.*)$")
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_WORD_RE = re.compile(r"[a-z0-9]{2,}")
_TELEMETRY_TOKEN_RE = re.compile(r"[a-z0-9_-]+")
_SIMPLE_SLUG_RE = re.compile(r"^[a-z0-9_-]+$")

_IGNORED_DOC_NAMES: frozenset[str] = frozenset({"README.md", "CHANGELOG.md"})

_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "asks",
        "at",
        "be",
        "been",
        "before",
        "being",
        "but",
        "by",
        "can",
        "did",
        "do",
        "does",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "more",
        "most",
        "must",
        "need",
        "needs",
        "no",
        "not",
        "of",
        "on",
        "only",
        "or",
        "other",
        "our",
        "over",
        "should",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "these",
        "they",
        "this",
        "those",
        "to",
        "use",
        "user",
        "using",
        "via",
        "wants",
        "was",
        "we",
        "were",
        "what",
        "when",
        "will",
        "with",
        "you",
        "your",
    }
)

_ACTION_SORT_PRIORITY: dict[str, int] = {
    "PRUNE": 0,
    "MERGE": 1,
    "PORTABILIZE": 2,
    "KEEP": 3,
}


def _safe_resolve(path: Path) -> Path | None:
    """Resolve symlinks safely without raising on broken links or symlink loops."""
    try:
        return path.resolve(strict=True)
    except OSError:
        return None


def _is_isolated_path(path: Path, resolved: Path | None = None) -> bool:
    """Return True if either the logical path or symlink target touches EZRA/Adecco."""
    if is_ezra_path(str(path)) or is_ezra_path(path.name):
        return True
    if resolved is not None and (is_ezra_path(str(resolved)) or is_ezra_path(resolved.name)):
        return True
    return False


def _scan_command_subdir(
    directory: Path,
    visited_dirs: set[Path],
    seen_files: set[Path],
    discovered: list[Path],
    depth: int,
    max_depth: int = 2,
) -> None:
    """Safely scan nested command subdirectories for markdown command files."""
    if depth > max_depth:
        return
    try:
        entries = sorted(directory.iterdir(), key=lambda p: p.name)
    except OSError:
        return

    for entry in entries:
        if entry.name.startswith(".") or _is_isolated_path(entry):
            continue
        resolved = _safe_resolve(entry)
        if resolved is None or _is_isolated_path(entry, resolved):
            continue

        if resolved.is_file():
            if entry.suffix.lower() == ".md" and resolved not in seen_files:
                seen_files.add(resolved)
                discovered.append(entry)
        elif resolved.is_dir():
            if resolved in visited_dirs:
                continue
            visited_dirs.add(resolved)
            skill_md = entry / "SKILL.md"
            skill_real = _safe_resolve(skill_md) if skill_md.exists() else None
            if skill_real is not None and skill_real.is_file():
                if not _is_isolated_path(skill_md, skill_real) and skill_real not in seen_files:
                    seen_files.add(skill_real)
                    discovered.append(skill_md)
            else:
                _scan_command_subdir(
                    entry,
                    visited_dirs,
                    seen_files,
                    discovered,
                    depth + 1,
                    max_depth=max_depth,
                )


def discover_skill_files(skill_dirs: list[Path] | None = None) -> list[Path]:
    """Discover skill and command markdown files while enforcing Tier-1 EZRA isolation.

    Scans `*/SKILL.md` inside skills directories and `*.md` inside commands
    directories. Follows symlinks safely using resolved-path cycle detection
    and excludes any path or symlink target matching `is_ezra_path(...)`.
    """
    roots = list(DEFAULT_SKILL_DIRS) if skill_dirs is None else [Path(d) for d in skill_dirs]

    visited_dirs: set[Path] = set()
    seen_files: set[Path] = set()
    discovered: list[Path] = []

    for raw_root in roots:
        root = raw_root.expanduser()
        if _is_isolated_path(root):
            continue
        root_real = _safe_resolve(root)
        if root_real is None or _is_isolated_path(root, root_real):
            continue

        if root_real.is_file():
            if root.suffix.lower() == ".md" and root_real not in seen_files:
                seen_files.add(root_real)
                discovered.append(root)
            continue

        if not root_real.is_dir() or root_real in visited_dirs:
            continue
        visited_dirs.add(root_real)

        # If caller passed a single skill directory directly containing SKILL.md
        direct_skill = root / "SKILL.md"
        direct_real = _safe_resolve(direct_skill) if direct_skill.exists() else None
        if direct_real is not None and direct_real.is_file():
            if not _is_isolated_path(direct_skill, direct_real) and direct_real not in seen_files:
                seen_files.add(direct_real)
                discovered.append(direct_skill)
            continue

        is_commands_root = root.name.lower() == "commands"
        try:
            entries = sorted(root.iterdir(), key=lambda p: p.name)
        except OSError:
            continue

        for entry in entries:
            if entry.name.startswith(".") or _is_isolated_path(entry):
                continue
            entry_real = _safe_resolve(entry)
            if entry_real is None or _is_isolated_path(entry, entry_real):
                continue

            if entry_real.is_file():
                if (
                    entry.suffix.lower() == ".md"
                    and (is_commands_root or entry.name not in _IGNORED_DOC_NAMES)
                    and entry_real not in seen_files
                ):
                    seen_files.add(entry_real)
                    discovered.append(entry)
            elif entry_real.is_dir():
                if entry_real in visited_dirs:
                    continue
                visited_dirs.add(entry_real)

                skill_md = entry / "SKILL.md"
                skill_real = _safe_resolve(skill_md) if skill_md.exists() else None
                if skill_real is not None and skill_real.is_file():
                    if not _is_isolated_path(skill_md, skill_real) and skill_real not in seen_files:
                        seen_files.add(skill_real)
                        discovered.append(skill_md)
                elif is_commands_root:
                    _scan_command_subdir(
                        entry,
                        visited_dirs,
                        seen_files,
                        discovered,
                        depth=1,
                        max_depth=2,
                    )

    discovered.sort(key=lambda p: str(p))
    return discovered


def parse_frontmatter(text: str) -> tuple[dict[str, str], str, bool]:
    """Parse leading YAML frontmatter with pure stdlib support for block scalars.

    Returns `(fields, body, has_complete_frontmatter)` where
    `has_complete_frontmatter` is True only when the document starts with `---`
    and defines non-empty `name:` and `description:` keys.
    """
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text, False

    raw_fm = match.group(1)
    body = text[match.end() :]
    lines = raw_fm.splitlines()
    fields: dict[str, str] = {}

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        km = _YAML_KEY_RE.match(line)
        if not km:
            idx += 1
            continue

        key = km.group(1).strip().lower()
        raw_val = km.group(2).strip()
        if raw_val in ("", "|", ">", "|-", ">-", "|+", ">+"):
            block_lines: list[str] = []
            idx += 1
            while idx < len(lines):
                nxt = lines[idx]
                if nxt.startswith((" ", "\t")):
                    stripped = nxt.strip()
                    if stripped:
                        block_lines.append(stripped)
                    idx += 1
                elif nxt.strip() == "":
                    idx += 1
                else:
                    break
            fields[key] = " ".join(block_lines).strip()
            continue

        if len(raw_val) >= 2 and raw_val[0] == raw_val[-1] and raw_val[0] in ("'", '"'):
            raw_val = raw_val[1:-1]
        fields[key] = raw_val.strip()
        idx += 1

    has_complete = bool(fields.get("name", "").strip()) and bool(
        fields.get("description", "").strip()
    )
    return fields, body, has_complete


def extract_skill_name(skill_path: Path, frontmatter: dict[str, str]) -> str:
    """Extract canonical skill name from frontmatter `name:` or path slug."""
    fm_name = frontmatter.get("name", "").strip()
    if fm_name:
        return fm_name
    if skill_path.name.upper() == "SKILL.MD":
        return skill_path.parent.name
    return skill_path.stem


def _candidate_slugs(skill_name: str, skill_path: Path) -> list[str]:
    """Derive deduplicated lowercase slugs for telemetry hit matching."""
    slugs: list[str] = []
    norm_name = skill_name.strip().lower()
    if norm_name:
        slugs.append(norm_name)
        hyphenated = re.sub(r"\s+", "-", norm_name)
        if hyphenated not in slugs:
            slugs.append(hyphenated)

    path_slug = (
        skill_path.parent.name.lower()
        if skill_path.name.upper() == "SKILL.MD"
        else skill_path.stem.lower()
    )
    if path_slug and path_slug not in slugs:
        slugs.append(path_slug)
    return slugs


def count_usage_hits(skill_name: str, skill_path: Path, telemetry_blob: str) -> int:
    """Count boundary-safe occurrences of skill name/slug inside telemetry text."""
    if not telemetry_blob:
        return 0
    lowered = telemetry_blob.lower()
    slugs = _candidate_slugs(skill_name, skill_path)
    if not slugs:
        return 0

    total = 0
    for slug in slugs:
        pattern = re.compile(r"(?<![a-z0-9_-])" + re.escape(slug) + r"(?![a-z0-9_-])")
        total += len(pattern.findall(lowered))
    return total


def score_portability(
    text: str,
    tokens: int,
    has_frontmatter: bool,
) -> tuple[float, list[str]]:
    """Score SkillOS cross-backbone portability (0-100) and detect vendor-lock signals."""
    score = 100.0
    vendor_lock_signals: list[str] = []

    claude_hits = 0
    for label, pattern in CLAUDE_LOCK_PATTERNS:
        if pattern.search(text):
            vendor_lock_signals.append(label)
            claude_hits += 1
    if claude_hits:
        score -= min(CLAUDE_PENALTY_CAP, CLAUDE_PENALTY_PER_SIGNAL * claude_hits)

    agy_hits = 0
    for label, pattern in ANTIGRAVITY_LOCK_PATTERNS:
        if pattern.search(text):
            vendor_lock_signals.append(label)
            agy_hits += 1
    if agy_hits:
        score -= min(ANTIGRAVITY_PENALTY_CAP, ANTIGRAVITY_PENALTY_PER_SIGNAL * agy_hits)

    if not has_frontmatter:
        score -= MISSING_FRONTMATTER_PENALTY

    if tokens > SEVERE_BLOAT_TOKENS:
        score -= SEVERE_BLOAT_PENALTY
    elif tokens > MODERATE_BLOAT_TOKENS:
        score -= MODERATE_BLOAT_PENALTY

    if not vendor_lock_signals and any(pat.search(text) for pat in UNIVERSAL_PATTERNS):
        score += UNIVERSAL_PORTABILITY_BONUS

    portable_score = round(max(0.0, min(100.0, score)), 1)
    return portable_score, vendor_lock_signals


def extract_semantic_tokens(frontmatter: dict[str, str], body: str) -> set[str]:
    """Extract normalized description and heading tokens for Jaccard overlap checks."""
    parts: list[str] = []
    desc = frontmatter.get("description", "").strip()
    if desc:
        parts.append(desc)

    in_fence = False
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if not in_fence:
            hm = _HEADING_RE.match(stripped)
            if hm:
                parts.append(hm.group(1))

    if not parts and body.strip():
        parts.append(body.strip()[:300])

    combined = " ".join(parts).lower()
    return {tok for tok in _WORD_RE.findall(combined) if tok not in _STOP_WORDS}


def compute_jaccard_similarity(tokens_a: set[str], tokens_b: set[str]) -> float:
    """Compute Jaccard similarity between two token sets."""
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


def shares_skill_prefix(name_a: str, name_b: str) -> bool:
    """Return True if two skill names belong to the same hyphen/underscore prefix family."""
    parts_a = [p for p in re.split(r"[-_]+", name_a.strip().lower()) if p]
    parts_b = [p for p in re.split(r"[-_]+", name_b.strip().lower()) if p]
    if not parts_a or not parts_b:
        return False
    if parts_a[0] != parts_b[0] or len(parts_a[0]) < 3:
        return False
    return len(parts_a) > 1 or len(parts_b) > 1


def classify_skill_action(
    tokens: int,
    has_frontmatter: bool,
    portable_score: float,
    usage_hits: int,
    overlap_with: list[str],
) -> str:
    """Classify skill curation action into PRUNE, MERGE, PORTABILIZE, or KEEP."""
    if (tokens > SEVERE_BLOAT_TOKENS and usage_hits == 0 and not has_frontmatter) or (
        tokens < STUB_MIN_TOKENS
    ):
        return "PRUNE"
    if len(overlap_with) >= 2 and usage_hits == 0:
        return "MERGE"
    if portable_score < PORTABILIZE_THRESHOLD:
        return "PORTABILIZE"
    return "KEEP"


def _build_entry_notes(
    action: str,
    tokens: int,
    has_frontmatter: bool,
    portable_score: float,
    vendor_lock_signals: list[str],
    usage_hits: int,
    overlap_with: list[str],
) -> str:
    """Generate concise single-line curation rationale with zero em dashes."""
    if action == "PRUNE":
        if tokens < STUB_MIN_TOKENS:
            return f"Empty or stub skill ({tokens} tokens)."
        return (
            f"Oversized ({tokens} tokens), zero telemetry hits, and incomplete YAML frontmatter."
        )
    if action == "MERGE":
        peers = ", ".join(overlap_with[:4])
        suffix = f" (+{len(overlap_with) - 4} more)" if len(overlap_with) > 4 else ""
        return f"Zero usage hits and overlaps with {len(overlap_with)} skills: {peers}{suffix}."
    if action == "PORTABILIZE":
        reasons: list[str] = []
        if vendor_lock_signals:
            reasons.append("vendor lock: " + ", ".join(vendor_lock_signals))
        if not has_frontmatter:
            reasons.append("missing name/description frontmatter")
        if tokens > SEVERE_BLOAT_TOKENS:
            reasons.append(f"token bloat ({tokens})")
        elif tokens > MODERATE_BLOAT_TOKENS:
            reasons.append(f"elevated size ({tokens} tokens)")
        detail = "; ".join(reasons) if reasons else f"portability score {portable_score:.1f}"
        return f"Portabilize to cross-backbone Markdown ({detail})."

    if usage_hits > 0:
        return f"Portable or actively used ({usage_hits} telemetry hits)."
    return "Lean cross-backbone Markdown skill."


def audit_skill_file(skill_path: Path, telemetry_blob: str = "") -> SkillAuditEntry:
    """Audit a single skill or command Markdown file for SkillOS portability."""
    path = Path(skill_path).expanduser()
    resolved = _safe_resolve(path)
    if _is_isolated_path(path, resolved):
        raise ValueError(f"Tier-1 EZRA isolation blocks auditing path: {path}")

    text = path.read_text(encoding="utf-8", errors="replace")
    frontmatter, _body, has_frontmatter = parse_frontmatter(text)
    name = extract_skill_name(path, frontmatter)
    if is_ezra_path(name):
        raise ValueError(f"Tier-1 EZRA isolation blocks auditing skill name: {name}")

    tokens = estimate_tokens(text)
    portable_score, vendor_lock_signals = score_portability(text, tokens, has_frontmatter)
    usage_hits = count_usage_hits(name, path, telemetry_blob)
    overlap_with: list[str] = []
    action = classify_skill_action(
        tokens=tokens,
        has_frontmatter=has_frontmatter,
        portable_score=portable_score,
        usage_hits=usage_hits,
        overlap_with=overlap_with,
    )
    notes = _build_entry_notes(
        action=action,
        tokens=tokens,
        has_frontmatter=has_frontmatter,
        portable_score=portable_score,
        vendor_lock_signals=vendor_lock_signals,
        usage_hits=usage_hits,
        overlap_with=overlap_with,
    )
    return SkillAuditEntry(
        name=name,
        path=str(path),
        tokens=tokens,
        has_frontmatter=has_frontmatter,
        portable_score=portable_score,
        vendor_lock_signals=vendor_lock_signals,
        usage_hits=usage_hits,
        action=action,
        overlap_with=overlap_with,
        notes=notes,
    )


def detect_skill_overlaps(
    entries: list[SkillAuditEntry],
    semantic_tokens_by_path: dict[str, set[str]],
) -> None:
    """Populate `overlap_with` across entries using Jaccard similarity and prefix families."""
    overlaps: dict[str, set[str]] = {entry.path: set() for entry in entries}

    for idx in range(len(entries)):
        entry_a = entries[idx]
        tokens_a = semantic_tokens_by_path.get(entry_a.path, set())
        if not tokens_a:
            continue
        for jdx in range(idx + 1, len(entries)):
            entry_b = entries[jdx]
            tokens_b = semantic_tokens_by_path.get(entry_b.path, set())
            if not tokens_b:
                continue

            similarity = compute_jaccard_similarity(tokens_a, tokens_b)
            same_prefix = shares_skill_prefix(entry_a.name, entry_b.name)
            if similarity >= OVERLAP_JACCARD_THRESHOLD or (
                same_prefix and similarity >= PREFIX_OVERLAP_JACCARD_THRESHOLD
            ):
                if entry_b.name != entry_a.name:
                    overlaps[entry_a.path].add(entry_b.name)
                    overlaps[entry_b.path].add(entry_a.name)

    for entry in entries:
        entry.overlap_with = sorted(overlaps.get(entry.path, set()))


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}


def load_telemetry_blob(db_path: Path = ANTIGRAVITY_DB) -> str:
    """Load non-EZRA telemetry text read-only from antigravity.db.

    Gracefully returns an empty string if the database or tables do not exist.
    """
    resolved = Path(db_path).expanduser()
    if not resolved.exists():
        return ""

    chunks: list[str] = []
    try:
        conn = open_antigravity_ro(resolved)
    except sqlite3.Error:
        return ""

    try:
        if _table_exists(conn, "tool_events"):
            cols = _table_columns(conn, "tool_events")
            if "file_path" in cols:
                for (val,) in conn.execute(
                    "SELECT file_path FROM tool_events WHERE file_path IS NOT NULL AND file_path != ''"
                ):
                    if val and not is_ezra_path(val):
                        chunks.append(str(val))
            if "metadata" in cols:
                for (val,) in conn.execute(
                    "SELECT metadata FROM tool_events WHERE metadata IS NOT NULL AND metadata != ''"
                ):
                    if val and not is_ezra_path(val):
                        chunks.append(str(val))

        if _table_exists(conn, "findings"):
            cols = _table_columns(conn, "findings")
            if "content" in cols:
                for (val,) in conn.execute(
                    "SELECT content FROM findings WHERE content IS NOT NULL AND content != ''"
                ):
                    if val and not is_ezra_path(val):
                        chunks.append(str(val))
    except sqlite3.Error:
        return ""
    finally:
        conn.close()

    return "\n".join(chunks)


def _collect_telemetry_usage_counts(
    db_path: Path,
    target_slugs: Iterable[str],
) -> Counter[str]:
    """Stream-count skill slug occurrences read-only from antigravity.db.

    Uses grouped queries on `tool_events` (`file_path`, `metadata`) and row-wise
    scanning on `findings` (`content`) to stay fast and low-memory on large DBs
    while matching the exact same semantics as `count_usage_hits`.
    """
    counts: Counter[str] = Counter()
    slug_set = {s.strip().lower() for s in target_slugs if s and s.strip()}
    if not slug_set:
        return counts

    resolved = Path(db_path).expanduser()
    if not resolved.exists():
        return counts

    simple_slugs = {s for s in slug_set if _SIMPLE_SLUG_RE.match(s)}
    complex_patterns = [
        (s, re.compile(r"(?<![a-z0-9_-])" + re.escape(s) + r"(?![a-z0-9_-])"))
        for s in slug_set
        if s not in simple_slugs
    ]

    def _scan_text(text: str, weight: int) -> None:
        if not text:
            return
        lowered = text.lower()
        if "ezra" in lowered or "adecco" in lowered:
            return
        if simple_slugs:
            for tok in _TELEMETRY_TOKEN_RE.findall(lowered):
                if tok in simple_slugs:
                    counts[tok] += weight
        for slug, pat in complex_patterns:
            hits = len(pat.findall(lowered))
            if hits:
                counts[slug] += hits * weight

    try:
        conn = open_antigravity_ro(resolved)
    except sqlite3.Error:
        return counts

    try:
        if _table_exists(conn, "tool_events"):
            cols = _table_columns(conn, "tool_events")
            if "file_path" in cols:
                for val, weight in conn.execute(
                    "SELECT file_path, COUNT(*) FROM tool_events "
                    "WHERE file_path IS NOT NULL AND file_path != '' "
                    "GROUP BY file_path"
                ):
                    _scan_text(str(val), int(weight))
            if "metadata" in cols:
                for val, weight in conn.execute(
                    "SELECT metadata, COUNT(*) FROM tool_events "
                    "WHERE metadata IS NOT NULL AND metadata != '' "
                    "GROUP BY metadata"
                ):
                    _scan_text(str(val), int(weight))

        if _table_exists(conn, "findings"):
            cols = _table_columns(conn, "findings")
            if "content" in cols:
                for (val,) in conn.execute(
                    "SELECT content FROM findings WHERE content IS NOT NULL AND content != ''"
                ):
                    _scan_text(str(val), 1)
    except sqlite3.Error:
        return counts
    finally:
        conn.close()

    return counts


def run_skill_curation(
    skill_dirs: list[Path] | None = None,
    db_path: Path = ANTIGRAVITY_DB,
) -> SkillCurationReport:
    """Run the full SkillOS Cross-Backbone Skill Curator pipeline.

    Discovers non-EZRA skill/command files, computes portability scores,
    cross-references read-only local telemetry from `antigravity.db`,
    detects cross-skill semantic/prefix overlap, classifies curation actions,
    and returns a `SkillCurationReport`.
    """
    skill_files = discover_skill_files(skill_dirs)

    entries: list[SkillAuditEntry] = []
    semantic_tokens_by_path: dict[str, set[str]] = {}
    slugs_by_path: dict[str, list[str]] = {}
    all_target_slugs: set[str] = set()

    for skill_path in skill_files:
        try:
            text = skill_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue

        frontmatter, body, has_frontmatter = parse_frontmatter(text)
        name = extract_skill_name(skill_path, frontmatter)
        if is_ezra_path(name) or is_ezra_path(str(skill_path)):
            continue

        tokens = estimate_tokens(text)
        portable_score, vendor_lock_signals = score_portability(text, tokens, has_frontmatter)
        slugs = _candidate_slugs(name, skill_path)

        path_str = str(skill_path)
        semantic_tokens_by_path[path_str] = extract_semantic_tokens(frontmatter, body)
        slugs_by_path[path_str] = slugs
        all_target_slugs.update(slugs)

        entries.append(
            SkillAuditEntry(
                name=name,
                path=path_str,
                tokens=tokens,
                has_frontmatter=has_frontmatter,
                portable_score=portable_score,
                vendor_lock_signals=vendor_lock_signals,
                usage_hits=0,
                action="KEEP",
                overlap_with=[],
                notes="",
            )
        )

    telemetry_counts = _collect_telemetry_usage_counts(Path(db_path), all_target_slugs)
    detect_skill_overlaps(entries, semantic_tokens_by_path)

    action_counts: dict[str, int] = {action: 0 for action in VALID_SKILL_ACTIONS}
    for entry in entries:
        slugs = slugs_by_path.get(entry.path, [])
        entry.usage_hits = sum(telemetry_counts.get(slug, 0) for slug in slugs)
        entry.action = classify_skill_action(
            tokens=entry.tokens,
            has_frontmatter=entry.has_frontmatter,
            portable_score=entry.portable_score,
            usage_hits=entry.usage_hits,
            overlap_with=entry.overlap_with,
        )
        entry.notes = _build_entry_notes(
            action=entry.action,
            tokens=entry.tokens,
            has_frontmatter=entry.has_frontmatter,
            portable_score=entry.portable_score,
            vendor_lock_signals=entry.vendor_lock_signals,
            usage_hits=entry.usage_hits,
            overlap_with=entry.overlap_with,
        )
        action_counts[entry.action] = action_counts.get(entry.action, 0) + 1

    entries.sort(
        key=lambda item: (
            _ACTION_SORT_PRIORITY.get(item.action, 99),
            item.portable_score,
            item.name.lower(),
            item.path,
        )
    )

    total_skills = len(entries)
    total_tokens = sum(entry.tokens for entry in entries)
    avg_portability = (
        round(sum(entry.portable_score for entry in entries) / total_skills, 1)
        if total_skills
        else 0.0
    )

    return SkillCurationReport(
        total_skills=total_skills,
        total_tokens=total_tokens,
        avg_portability=avg_portability,
        action_counts=action_counts,
        skills=entries,
        generated_at=utc_now_iso(),
    )


__all__ = [
    "ANTIGRAVITY_LOCK_PATTERNS",
    "CLAUDE_LOCK_PATTERNS",
    "DEFAULT_SKILL_DIRS",
    "OVERLAP_JACCARD_THRESHOLD",
    "PORTABILIZE_THRESHOLD",
    "PREFIX_OVERLAP_JACCARD_THRESHOLD",
    "audit_skill_file",
    "classify_skill_action",
    "compute_jaccard_similarity",
    "count_usage_hits",
    "detect_skill_overlaps",
    "discover_skill_files",
    "extract_semantic_tokens",
    "extract_skill_name",
    "load_telemetry_blob",
    "parse_frontmatter",
    "run_skill_curation",
    "score_portability",
    "shares_skill_prefix",
]
