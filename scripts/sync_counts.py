#!/usr/bin/env python3
"""Read-only ResearchGravity corpus counter and MANIFEST.json generator.

Reads ~/.agent-core/storage/antigravity.db in SQLite read-only mode so it never
mutates or locks the live corpus, writes deterministic MANIFEST.json with
timestamp_utc, exact counts, denominator notes, and SHA-256 digest, and
optionally updates the four corpus badges in README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path.home() / ".agent-core" / "storage" / "antigravity.db"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "MANIFEST.json"
DEFAULT_README = REPO_ROOT / "README.md"


def query_counts(db_path: Path) -> dict[str, int]:
    uri = f"file:{db_path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        return {
            "sessions": int(cur.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]),
            "findings": int(cur.execute("SELECT COUNT(*) FROM findings").fetchone()[0]),
            "papers": int(cur.execute("SELECT COUNT(*) FROM papers").fetchone()[0]),
            "urls": int(cur.execute("SELECT COUNT(*) FROM urls").fetchone()[0]),
        }
    finally:
        conn.close()


def canonical_sha256(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_manifest(counts: dict[str, int], db_path: Path) -> dict:
    core = {
        "schema": "researchgravity.manifest.v1",
        "source_db": "antigravity.db (local read-only snapshot)",
        "counts": counts,
        "denominators": {
            "sessions": "total rows in sessions table (active + archived)",
            "findings": "total rows in findings table across all sessions",
            "papers": "distinct rows in papers table (arXiv IDs / DOIs)",
            "urls": "distinct (session_id, url) rows in urls table",
        },
        "caveat": "Self-reported local database counts as of timestamp_utc; cached README mirrors may lag until synced.",
    }
    digest = canonical_sha256(core)
    return {
        **core,
        "content_sha256": digest,
        "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }


def update_readme_badges(readme_path: Path, counts: dict[str, int]) -> bool:
    original = readme_path.read_text(encoding="utf-8")
    updated = original
    replacements = [
        (r"(badge/Sessions-)[\d,]+(-)", rf"\g<1>{counts['sessions']:,}\g<2>"),
        (r"(badge/Findings-)[\d,]+(-)", rf"\g<1>{counts['findings']:,}\g<2>"),
        (r"(badge/Papers-)[\d,]+(-)", rf"\g<1>{counts['papers']:,}\g<2>"),
        (r"(badge/URLs-)[\d,]+(-)", rf"\g<1>{counts['urls']:,}\g<2>"),
    ]
    for pattern, repl in replacements:
        updated = re.sub(pattern, repl, updated, count=1)
    if updated != original:
        readme_path.write_text(updated, encoding="utf-8")
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync ResearchGravity counts from antigravity.db.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--readme", type=Path, default=DEFAULT_README)
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()

    if not args.db.exists():
        raise FileNotFoundError(f"Database not found: {args.db}")

    counts = query_counts(args.db)
    manifest = build_manifest(counts, args.db)
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    readme_changed = update_readme_badges(args.readme, counts) if args.update_readme else False

    print(
        json.dumps(
            {
                "ok": True,
                "manifest": str(args.manifest),
                "counts": counts,
                "content_sha256": manifest["content_sha256"],
                "readme_updated": readme_changed,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
