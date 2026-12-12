#!/usr/bin/env python3
"""
Zero-Cost Local sqlite-vec Findings Backfill
============================================

Populates ~/.agent-core/storage/antigravity_vec.db (vec_findings) from
~/.agent-core/storage/antigravity.db using local SentenceTransformer
(all-MiniLM-L6-v2, 384d zero-padded to 1024d). Never invokes Cohere or any
paid embedding API.

Resumable: skips findings already present in finding_vectors with a matching
SHA-256 content_hash.

Usage:
  python3 scripts/backfill/backfill_local_vec.py --limit 1000
  python3 scripts/backfill/backfill_local_vec.py --all
"""

import argparse
import asyncio
import hashlib
import json
import sqlite3
import struct
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

# Ensure repo root is importable when run as a script
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from storage.sqlite_vec import (  # noqa: E402
    AGENT_CORE_DIR,
    EMBEDDING_DIM,
    SBERT_MODEL,
    VEC_DB_PATH,
    SqliteVecDB,
)

DEFAULT_SQLITE_DB = AGENT_CORE_DIR / "storage" / "antigravity.db"


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:32]


def _pad_to_dim(vec: Sequence[float], target_dim: int = EMBEDDING_DIM) -> List[float]:
    values = [float(x) for x in vec]
    if len(values) >= target_dim:
        return values[:target_dim]
    return values + [0.0] * (target_dim - len(values))


def _load_local_encoder(
    model_name: str = SBERT_MODEL, batch_size: int = 64
) -> Callable[[List[str]], List[List[float]]]:
    """Load local SentenceTransformer encoder (zero paid API calls)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def _encode(texts: List[str]) -> List[List[float]]:
        arr = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [row.tolist() for row in arr]

    return _encode


def _fetch_source_findings(db_path: Path, limit: Optional[int]) -> List[Dict]:
    """Read active findings from antigravity.db (uses findings_active view when present)."""
    if not db_path.exists():
        raise FileNotFoundError(f"Source SQLite database not found: {db_path}")

    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        has_active_view = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='view' AND name='findings_active'"
            ).fetchone()
            is not None
        )
        source_relation = "findings_active" if has_active_view else "findings"
        base_sql = (
            "SELECT id, session_id, content, type, project, confidence, created_at "
            f"FROM {source_relation} "
            "WHERE content IS NOT NULL AND length(trim(content)) > 0 "
            "ORDER BY created_at DESC"
        )
        if limit is not None and limit > 0:
            rows = conn.execute(base_sql + " LIMIT ?", (limit,)).fetchall()
        else:
            rows = conn.execute(base_sql).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


async def backfill_local_findings(
    source_db: Path = DEFAULT_SQLITE_DB,
    vec_db_path: Path = VEC_DB_PATH,
    limit: Optional[int] = 1000,
    batch_size: int = 64,
    encoder: Optional[Callable[[List[str]], List[List[float]]]] = None,
) -> Dict[str, object]:
    """Backfill findings into sqlite-vec using strictly local embeddings."""
    t0 = time.monotonic()

    # Initialize schema and virtual vec_* tables in strictly local mode ($0 cost)
    vec_db = SqliteVecDB(db_path=vec_db_path, local_only=True)
    await vec_db.initialize()
    if not vec_db._vec_extension_loaded:
        raise RuntimeError(
            "sqlite-vec extension could not be loaded on this Python sqlite3 build"
        )

    source_rows = _fetch_source_findings(source_db, limit=limit)
    if not source_rows:
        return {
            "scanned": 0,
            "indexed": 0,
            "skipped": 0,
            "total_vec_findings": 0,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }

    # Check existing hashes for resumability
    async with vec_db.connection() as db:
        cur = await db.execute(
            "SELECT finding_id, vec_rowid, content_hash FROM finding_vectors"
        )
        existing = {r[0]: (r[1], r[2]) for r in await cur.fetchall()}

    to_index: List[tuple[Dict, str, Optional[int]]] = []
    skipped = 0
    for row in source_rows:
        content = (row.get("content") or "").strip()
        if not content:
            skipped += 1
            continue
        ch = _content_hash(content[:2000])
        prev = existing.get(row["id"])
        if prev is not None and prev[1] == ch:
            skipped += 1
            continue
        to_index.append((row, ch, prev[0] if prev is not None else None))

    if to_index:
        encode_fn = encoder or _load_local_encoder(SBERT_MODEL, batch_size=batch_size)
    else:
        encode_fn = None

    indexed = 0
    now_iso = datetime.now().isoformat()

    async with vec_db.connection() as db:
        for start in range(0, len(to_index), batch_size):
            chunk = to_index[start : start + batch_size]
            texts = [(r["content"] or "").strip()[:2000] for r, _, _ in chunk]
            raw_vecs = encode_fn(texts) if encode_fn else []

            for (row, ch, existing_rowid), text, vec in zip(chunk, texts, raw_vecs):
                padded = _pad_to_dim(vec, EMBEDDING_DIM)
                vec_blob = struct.pack(f"{EMBEDDING_DIM}f", *padded)
                meta = {
                    "type": row.get("type") or "finding",
                    "project": row.get("project"),
                    "session_id": row.get("session_id"),
                    "confidence": row.get("confidence"),
                    "created_at": row.get("created_at"),
                }
                meta_json = json.dumps(meta)

                if existing_rowid is not None:
                    rowid = existing_rowid
                    await db.execute(
                        "UPDATE vector_metadata SET content = ?, metadata = ? WHERE rowid = ?",
                        (text, meta_json, rowid),
                    )
                    await db.execute("DELETE FROM vec_findings WHERE rowid = ?", (rowid,))
                else:
                    cur = await db.execute(
                        """
                        INSERT INTO vector_metadata (entity_type, entity_id, content, metadata)
                        VALUES ('finding', ?, ?, ?)
                        """,
                        (row["id"], text, meta_json),
                    )
                    rowid = cur.lastrowid

                await db.execute(
                    "INSERT INTO vec_findings (rowid, embedding) VALUES (?, ?)",
                    (rowid, vec_blob),
                )
                await db.execute(
                    """
                    INSERT OR REPLACE INTO finding_vectors
                    (finding_id, vec_rowid, content_hash, embedded_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (row["id"], rowid, ch, now_iso),
                )
                indexed += 1

            await db.commit()

        # Record embedding model so SqliteVecDB queries stay aligned with local SBERT
        await db.execute(
            "INSERT OR REPLACE INTO vec_index_meta (key, value) VALUES ('embedding_model', ?)",
            (SBERT_MODEL,),
        )
        await db.execute(
            "INSERT OR REPLACE INTO vec_index_meta (key, value) VALUES ('embedding_dim', ?)",
            (str(EMBEDDING_DIM),),
        )
        await db.commit()

        cur = await db.execute("SELECT COUNT(*) FROM vec_findings")
        total_vec = (await cur.fetchone())[0]

    return {
        "scanned": len(source_rows),
        "indexed": indexed,
        "skipped": skipped,
        "total_vec_findings": total_vec,
        "embedding_model": SBERT_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Zero-cost local SBERT backfill into sqlite-vec vec_findings"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Max recent findings to index (default: 1000; ignored when --all is set)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Backfill all findings from antigravity.db",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for local SBERT encoding (default: 64)",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_SQLITE_DB,
        help="Path to source antigravity.db",
    )
    parser.add_argument(
        "--vec-db",
        type=Path,
        default=VEC_DB_PATH,
        help="Path to destination antigravity_vec.db",
    )
    args = parser.parse_args()

    effective_limit = None if args.all else args.limit
    summary = asyncio.run(
        backfill_local_findings(
            source_db=args.db,
            vec_db_path=args.vec_db,
            limit=effective_limit,
            batch_size=args.batch_size,
        )
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
