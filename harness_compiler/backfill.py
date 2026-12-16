"""Safe non-destructive Top 100 paper backfill into antigravity.db."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .models import is_ezra_path, utc_now_iso
from .store import ANTIGRAVITY_DB, open_antigravity_ro

DEFAULT_AUDIT_JSON = Path(
    "/Users/dicoangelo/.gemini/antigravity/brain/"
    "5c94beb6-2b0c-4dd8-adef-9660d55137c6/scratch/top100_rg_audit.json"
)

ARXIV_API_ENDPOINT = "https://export.arxiv.org/api/query"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
NUMERIC_ARXIV_RE = re.compile(r"^\d{4}\.\d{4,5}(?:v\d+)?$")
ARXIV_ID_STRIP_VERSION_RE = re.compile(r"v\d+$")

HIGH_PRIORITY_CATEGORIES: frozenset[str] = frozenset(
    {
        "agents and reliability",
        "evaluation",
        "world models",
        "architectures",
    }
)

HIGH_PRIORITY_TITLE_RE = re.compile(
    r"\b("
    r"harness|meta-harness|agent|agents|agentic|eval|evaluation|benchmark|bench|"
    r"world[\s-]model|world[\s-]models|architecture|architectures|"
    r"claude\.md|skillos|freehand|catastrophic\s+remembering"
    r")\b",
    re.IGNORECASE,
)

PAPERS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS papers (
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
CREATE INDEX IF NOT EXISTS idx_papers_relevance ON papers(relevance);
CREATE INDEX IF NOT EXISTS idx_papers_applied ON papers(applied);
"""


def _derive_paper_id(row: dict[str, Any]) -> str:
    """Return a clean non-empty paper ID from audit row id, URL, or title."""
    raw_id = row.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()

    raw_url = str(row.get("url") or "").strip()
    if raw_url:
        parsed = urllib.parse.urlparse(raw_url)
        segments = [seg for seg in parsed.path.split("/") if seg]
        if segments:
            slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", segments[-1]).strip("-").lower()
            if slug:
                return slug

    title = str(row.get("title") or "").strip()
    if title:
        slug = re.sub(r"[^a-zA-Z0-9]+", "-", title.lower()).strip("-")[:48]
        if slug:
            return slug

    digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return f"top100-{digest}"


def _is_numeric_arxiv_id(paper_id: str) -> bool:
    """Return True if paper_id is a standard numeric arXiv identifier."""
    return bool(NUMERIC_ARXIV_RE.match(paper_id))


def _score_relevance(category: str, title: str) -> int:
    """Assign relevance=5 to harness/agent/eval/world-model/architecture papers, else 4."""
    cat_lower = (category or "").strip().lower()
    if cat_lower in HIGH_PRIORITY_CATEGORIES:
        return 5
    if HIGH_PRIORITY_TITLE_RE.search(title or ""):
        return 5
    return 4


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def fetch_arxiv_metadata(
    arxiv_ids: list[str],
    batch_size: int = 25,
    timeout_seconds: float = 12.0,
) -> dict[str, dict[str, Any]]:
    """Batch-fetch authors and abstracts from export.arxiv.org with offline fallback."""
    clean_ids = [pid for pid in arxiv_ids if _is_numeric_arxiv_id(pid)]
    if not clean_ids:
        return {}

    fetched: dict[str, dict[str, Any]] = {}
    for start in range(0, len(clean_ids), max(1, batch_size)):
        chunk = clean_ids[start : start + batch_size]
        query = urllib.parse.urlencode(
            {
                "id_list": ",".join(chunk),
                "start": 0,
                "max_results": len(chunk),
            }
        )
        req = urllib.request.Request(
            f"{ARXIV_API_ENDPOINT}?{query}",
            headers={"User-Agent": "researchgravity-harness-compiler/0.1 (stdlib)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                payload = resp.read()
            root = ET.fromstring(payload)
        except (urllib.error.URLError, TimeoutError, OSError, ET.ParseError, ValueError):
            continue

        for entry in root.findall("atom:entry", ATOM_NS):
            id_el = entry.find("atom:id", ATOM_NS)
            if id_el is None or not id_el.text:
                continue
            raw_entry_id = id_el.text.strip().rstrip("/").split("/")[-1]
            canonical_id = ARXIV_ID_STRIP_VERSION_RE.sub("", raw_entry_id)

            authors: list[str] = []
            for author_el in entry.findall("atom:author", ATOM_NS):
                name_el = author_el.find("atom:name", ATOM_NS)
                if name_el is not None and name_el.text:
                    name = _normalize_whitespace(name_el.text)
                    if name:
                        authors.append(name)

            summary_el = entry.find("atom:summary", ATOM_NS)
            abstract = _normalize_whitespace(summary_el.text if summary_el is not None else "")

            title_el = entry.find("atom:title", ATOM_NS)
            api_title = _normalize_whitespace(title_el.text if title_el is not None else "")

            fetched[canonical_id] = {
                "authors": authors,
                "abstract": abstract,
                "title": api_title,
            }

    return fetched


def _load_existing_paper_ids(db_path: Path) -> set[str]:
    """Read existing primary keys from papers table read-only if DB exists."""
    resolved = Path(db_path).expanduser()
    if not resolved.exists():
        return set()
    try:
        conn = open_antigravity_ro(resolved)
    except sqlite3.OperationalError:
        return set()
    try:
        rows = conn.execute("SELECT id FROM papers").fetchall()
        return {str(row[0]) for row in rows if row[0] is not None}
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()


def backfill_top100(
    audit_json: Path = DEFAULT_AUDIT_JSON,
    db_path: Path = ANTIGRAVITY_DB,
    dry_run: bool = False,
    fetch_arxiv: bool = True,
) -> dict[str, Any]:
    """Backfill uncaptured alphaXiv Top 100 papers into antigravity.db via INSERT OR IGNORE."""
    audit_path = Path(audit_json).expanduser()
    target_db = Path(db_path).expanduser()

    raw_rows = json.loads(audit_path.read_text(encoding="utf-8"))
    if not isinstance(raw_rows, list):
        raise ValueError(f"Expected JSON list in {audit_path}")

    missed_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        if row.get("captured_anywhere_rg"):
            continue
        paper_id = _derive_paper_id(row)
        title = str(row.get("title") or "").strip()
        url = str(row.get("url") or "").strip()
        if is_ezra_path(paper_id) or is_ezra_path(title) or is_ezra_path(url):
            continue
        if paper_id in seen_ids:
            continue
        seen_ids.add(paper_id)
        missed_records.append(
            {
                "id": paper_id,
                "title": title,
                "url": url or (f"https://arxiv.org/abs/{paper_id}" if _is_numeric_arxiv_id(paper_id) else ""),
                "category": str(row.get("category") or "").strip(),
                "neurips_2026": bool(row.get("neurips_2026", False)),
                "num": row.get("num"),
            }
        )

    existing_ids = _load_existing_paper_ids(target_db)
    pending_records = [rec for rec in missed_records if rec["id"] not in existing_ids]
    skipped_existing = len(missed_records) - len(pending_records)

    if dry_run:
        return {
            "total_missed": len(missed_records),
            "inserted": 0,
            "would_insert": len(pending_records),
            "skipped_existing": skipped_existing,
            "dry_run": True,
            "arxiv_fetched": 0,
            "ids": [rec["id"] for rec in pending_records],
        }

    arxiv_meta: dict[str, dict[str, Any]] = {}
    if fetch_arxiv and pending_records:
        numeric_ids = [rec["id"] for rec in pending_records if _is_numeric_arxiv_id(rec["id"])]
        arxiv_meta = fetch_arxiv_metadata(numeric_ids)

    now_iso = utc_now_iso()
    target_db.parent.mkdir(parents=True, exist_ok=True)
    inserted_ids: list[str] = []
    actual_skipped = 0

    conn = sqlite3.connect(str(target_db), timeout=15.0)
    try:
        conn.executescript(PAPERS_TABLE_DDL)
        for rec in missed_records:
            pid = rec["id"]
            fetched = arxiv_meta.get(pid, {})
            title = rec["title"] or fetched.get("title") or pid
            authors = fetched.get("authors") or []
            abstract = fetched.get("abstract") or ""
            relevance = _score_relevance(rec["category"], title)
            metadata_obj: dict[str, Any] = {
                "source": "alphaxiv_top100_2026",
                "category": rec["category"],
                "neurips_2026": rec["neurips_2026"],
                "backfilled_at": now_iso,
            }
            if rec.get("num") is not None:
                metadata_obj["top100_rank"] = rec["num"]

            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO papers (
                    id,
                    title,
                    authors,
                    abstract,
                    url,
                    relevance,
                    applied,
                    session_ids,
                    metadata,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    title,
                    json.dumps(authors, ensure_ascii=False),
                    abstract,
                    rec["url"],
                    relevance,
                    0,
                    "[]",
                    json.dumps(metadata_obj, ensure_ascii=False),
                    now_iso,
                ),
            )
            if cursor.rowcount == 1:
                inserted_ids.append(pid)
            else:
                actual_skipped += 1
        conn.commit()
    finally:
        conn.close()

    return {
        "total_missed": len(missed_records),
        "inserted": len(inserted_ids),
        "would_insert": len(pending_records),
        "skipped_existing": actual_skipped,
        "dry_run": False,
        "arxiv_fetched": len(arxiv_meta),
        "ids": inserted_ids,
    }
